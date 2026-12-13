#
# @BEGIN LICENSE
#
# Psi4: an open-source quantum chemistry software package
#
# Copyright (c) 2007-2026 The Psi4 Developers.
#
# The copyrights for code used from other parties are included in
# the corresponding files.
#
# This file is part of Psi4.
#
# Psi4 is free software; you can redistribute it and/or modify
# it under the terms of the GNU Lesser General Public License as published by
# the Free Software Foundation, version 3.
#
# Psi4 is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU Lesser General Public License for more details.
#
# You should have received a copy of the GNU Lesser General Public License along
# with Psi4; if not, write to the Free Software Foundation, Inc.,
# 51 Franklin Street, Fifth Floor, Boston, MA 02110-1301 USA.
#
# @END LICENSE
#

import time

import numpy as np

from psi4 import core

from ...p4util import solvers
from .sapt_util import _without_vv10_response, print_sapt_var, solve_device_sapt_response
import einsums as ein
import einsums.graph as cg
import einsums.rc

# Turn off einsums' profiler unless the user chose a setting (``None`` is
# einsums' "unset").  Builds ship with EINSUMS_WITH_PROFILER=ON and record by
# default; tight inner-loop contractions open one profiling zone per call, and
# the single consumer thread draining them slows the MKL GEMMs that follow.
# The runtime reads einsums.rc once, on first use, so this must run at import.
# Leave both alone when ``--einsums:profile:*`` was given on the command line:
# einsums rejects an rc setting and a flag that disagree.
if not any(o.startswith("--einsums:profile:") for o in getattr(ein, "cli_options", [])):
    if einsums.rc.profile_disable is None:
        einsums.rc.profile_disable = True
    if einsums.rc.profile_report is None:
        einsums.rc.profile_report = False


# --------------------------------------------------------------------------
# einsums v2 interop
#
# einsums v2 exposes no Python constructor that wraps foreign memory: a tensor
# owns its buffer, ``numpy.asarray(tensor)`` is a zero-copy view *out*, and
# anything going *in* (``einsums.asarray``) copies.  A psi4 ``core.Matrix``
# therefore cannot be handed to ``einsums.linalg`` as a view, the way v1's
# numpy-backed ``ein.core.*`` entry points were used in this module.
#
# The helpers below make every psi4 <-> einsums crossing explicit: a crossing
# is one O(N^2) copy, while the work that matters -- the gemm chains -- stays
# inside einsums tensors from the first factor to the last.  Hot accumulators
# are created as einsums tensors so their axpy traffic never crosses back.
# --------------------------------------------------------------------------

_EIN_TENSORS = (ein.RuntimeTensorD, ein.RuntimeTensorViewD)


def _is_ein(x) -> bool:
    """True for an einsums double-precision tensor or tensor view."""
    return isinstance(x, _EIN_TENSORS)


def _arr(x) -> np.ndarray:
    """A numpy view of a psi4 Matrix/Vector, einsums tensor, or ndarray."""
    if _is_ein(x) or isinstance(x, np.ndarray):
        return np.asarray(x)
    return x.np


def _ein(x, name: str = "tmp"):
    """``x`` as an einsums tensor, copying only if it is not one already."""
    if _is_ein(x):
        return x
    return ein.asarray(_arr(x), name=name)


def _ein_zeros(*dims, name: str = "zeros"):
    """A zeroed einsums tensor of the given shape."""
    return ein.create_zero_tensor(name, [int(d) for d in dims])


def _ein_clone(x, name: str = "clone", scale: float = 1.0):
    """A fresh einsums tensor holding ``scale * x``, whatever ``x`` is."""
    out = ein.array(_arr(x), name=name)
    if scale != 1.0:
        ein.linalg.scale(scale, out)
    return out


def _mat(x) -> core.Matrix:
    """``x`` as a psi4 Matrix, copying only if it is not one already."""
    if isinstance(x, core.Matrix):
        return x
    return core.Matrix.from_array(_arr(x))


def _axpy(alpha: float, X, Y):
    """``Y += alpha * X`` through einsums, for any mix of Matrix/ndarray/tensor.

    A psi4-owned destination is written back explicitly, since einsums cannot
    accumulate into memory it does not own.  Pass einsums tensors on both
    sides (or a ``.T`` view of one) to keep the update copy-free.
    """
    if _is_ein(Y):
        ein.linalg.axpy(alpha, _ein(X, name="axpy_src"), Y)
        return Y
    dest = _arr(Y)
    acc = _ein(dest, name="axpy_dest")
    ein.linalg.axpy(alpha, _ein(X, name="axpy_src"), acc)
    dest[...] = np.asarray(acc)
    return Y


def _dot(X, Y) -> float:
    """Full inner product of two tensors/matrices/arrays, through einsums."""
    return ein.linalg.dot(_ein(X, name="dot_x"), _ein(Y, name="dot_y"))


# --------------------------------------------------------------------------
# einsums v2 ComputeGraph
#
# v1 had no choice but to walk a matrix chain left to right, one
# ``ein.core.gemm`` at a time, which is why the chains in this module used to
# carry hand-hoisted intermediates: a subproduct shared by several terms had
# to be spotted by hand or paid for twice, and the hoisted value then had to
# be threaded through the call sites.
#
# v2 can hand a whole block of chains over instead.  Inside a
# :class:`graph_block` every einsums op is recorded rather than run, and on
# exit the default pipeline gets to restructure the block: CSE collapses the
# subproducts the terms share, DistributiveFactoring folds the linear
# combinations that feed one accumulator into a single contraction, and
# ContractionPlanning re-parenthesizes what is left.  The terms can therefore
# be written the way the equations read, with no hoisting at all.
#
# The one rule is that a chain's interior values must be graph-owned and
# unaliased -- a value read outside the chain makes the eliminated write
# observable, so the passes decline the chain rather than change semantics.
# That is exactly what hand-hoisting violates, and why the hoisting has to go
# away for the graph to be able to do anything.
# --------------------------------------------------------------------------

_ACTIVE_BLOCK = None


class graph_block:
    """Capture a block of matrix-chain algebra into one einsums ComputeGraph.

    Nothing inside the ``with`` body executes until the block exits, so only
    tensor algebra may appear in it: reading a value back on the host
    (:func:`_mat`, :func:`_dot`, ``numpy.asarray``, a ``core.Matrix``
    constructor, a JK build) would see a buffer the graph has not written yet.
    Values needed after the block must be written into tensors created
    *outside* it, since graph-owned intermediates are freed after their last
    consumer.

    Entering a block while one is already active is a no-op that joins the
    outer graph, so a captured function may call another one.
    """

    def __init__(self, name: str, optimize: bool = True):
        self.name = name
        self._optimize = optimize
        self.g = None
        self._cap = None
        self._outer = False

    def tensor(self, *dims, name: str = "tmp"):
        """A graph-owned intermediate, or a plain tensor outside a block."""
        dims = [int(d) for d in dims]
        if self.g is None:
            return ein.create_zero_tensor(name, dims)
        return self.g.create_tensor(name, dims)

    def __enter__(self):
        global _ACTIVE_BLOCK
        if _ACTIVE_BLOCK is not None:
            return _ACTIVE_BLOCK
        self._outer = True
        self.g = cg.Graph(self.name)
        self._cap = cg.capture(self.g)
        self._cap.__enter__()
        _ACTIVE_BLOCK = self
        return self

    def __exit__(self, exc_type, exc, tb):
        global _ACTIVE_BLOCK
        if not self._outer:
            return False
        self._cap.__exit__(exc_type, exc, tb)
        _ACTIVE_BLOCK = None
        if exc_type is None:
            if self._optimize:
                self.g.optimize()
            self.g.set_executor(cg.SequentialExecutor())
            self.g.execute()
        # Release the Graph as soon as it has run.  optimize()'s free pass
        # drops most intermediates at their last consumer, but the ones it
        # declines stay alive as long as the Graph does, which otherwise means
        # until the enclosing function returns.  Measured on peptide/aug-cc-
        # pVDZ this recovers 20 MB at fdisp0_setup and 7 MB at induction_jk_C.
        self.g = None
        return False


def _gemm_spec(trans_a: str, trans_b: str) -> str:
    """The einsum spec for ``C = op(A) @ op(B)`` with the given transposes."""
    return "ij <- %s ; %s" % ("ik" if trans_a == "N" else "ki",
                              "kj" if trans_b == "N" else "jk")


def chain_into(out, factors: list, transposes: str = None, coef: float = 1.0,
               beta: float = 1.0, name: str = "chain"):
    """``out = beta * out + coef * F1 F2 ... Fn``, as one matrix chain.

    Every factor must already be an einsums tensor.  Interior products go to
    graph-owned intermediates when a :class:`graph_block` is active, which is
    what lets the passes eliminate or re-order them; outside a block the chain
    is evaluated eagerly, left to right, into ordinary tensors.

    Parameters
    ----------
    out
        Destination tensor, accumulated into unless ``beta`` is 0.
    factors
        The chain, in order.
    transposes
        One flag per factor, ``"N"`` or ``"T"`` (default all ``"N"``).
    coef, beta
        ``out = beta * out + coef * (chain)``.
    """
    n = len(factors)
    tr = transposes if transposes is not None else "N" * n
    blk = _ACTIVE_BLOCK
    if n == 1:
        if beta != 1.0:
            ein.linalg.scale(beta, out)
        ein.linalg.axpy(coef, factors[0], out)
        return out
    A, at = factors[0], tr[0]
    for i in range(1, n):
        B, bt = factors[i], tr[i]
        if i == n - 1:
            dest, c_pf, ab_pf = out, beta, coef
        else:
            rows = A.shape[1] if at == "T" else A.shape[0]
            cols = B.shape[0] if bt == "T" else B.shape[1]
            dest = (blk.tensor(rows, cols, name="%s_%d" % (name, i)) if blk
                    else _ein_zeros(rows, cols, name="%s_%d" % (name, i)))
            c_pf, ab_pf = 0.0, 1.0
        if blk is not None:
            ein.einsum(_gemm_spec(at, bt), dest, A, B, c_pf=c_pf, ab_pf=ab_pf)
        else:
            ein.linalg.gemm(ab_pf, A, B, c_pf, dest,
                            trans_a=(at == "T"), trans_b=(bt == "T"))
        A, at = dest, "N"
    return out


def chain_sum(out, terms: list, beta: float = 0.0, name: str = "term"):
    """``out = beta * out + sum_t coef_t * (chain_t)`` over a list of chains.

    ``terms`` holds ``(coef, factors, transposes)`` triples.  Handed to a
    :class:`graph_block` the whole sum becomes one graph, and the subproducts
    the terms have in common are found by the passes rather than by hand.
    """
    for i, (coef, factors, tr) in enumerate(terms):
        chain_into(out, factors, tr, coef=coef,
                   beta=(beta if i == 0 else 1.0), name="%s%d" % (name, i))
    return out


def chain_gemm_einsums(
    tensors: list,
    transposes: list[str] = None,
    prefactors_C: list[float] = None,
    prefactors_AB: list[float] = None,
    return_tensors: list[bool] = None,
    out: str = "matrix",
):
    """
    Multiply input matrices left to right using einsums v2.

    Each input is copied in at most once and every intermediate stays
    einsums-owned, so an N-factor chain crosses the psi4/einsums boundary N
    times instead of once per gemm.

    Parameters
    ----------
    tensors : list
        Factors of the chain, as psi4 Matrices, numpy arrays, or einsums
        tensors (any mix).
    transposes : list[str], optional
        One operation per input tensor: "N" or "T". Computed intermediates are
        never transposed again.
    prefactors_C : list[float], optional
        One GEMM beta per multiplication link. Each output starts at zero, so
        these do not accumulate an earlier product.
    prefactors_AB : list[float], optional
        One GEMM alpha per multiplication link (length ``len(tensors) - 1``).
        Each alpha scales that link's product, including all preceding products.
    return_tensors : list[bool], optional
        List indicating which intermediate tensors should be returned. If None,
        only the final tensor is returned. Note that these are only
        intermediate tensors and final tensor; hence, the length of this list
        should be one less than the number of tensors.
    out : {"matrix", "tensor"}, optional
        Return psi4 Matrices (default, so call sites are unchanged) or the
        einsums tensors themselves. Use ``"tensor"`` when the result feeds
        straight back into einsums, to skip the copy out.
    """
    N = len(tensors)
    if transposes is None:
        transposes = ["N"] * N
    if prefactors_C is None:
        prefactors_C = [0.0] * (N - 1)
    if prefactors_AB is None:
        prefactors_AB = [1.0] * (N - 1)

    # one boundary crossing per input factor, then stay in einsums
    ein_inputs = [_ein(t, name=f"chain_in{i}") for i, t in enumerate(tensors)]
    computed_tensors = [ein_inputs[0]]
    try:
        for i in range(N - 1):
            A = computed_tensors[-1]
            B = ein_inputs[i + 1]

            # For intermediate results (i > 0), always use 'N' for T1
            # since A is a computed intermediate
            T1 = transposes[i] if i == 0 else "N"
            T2 = transposes[i + 1]
            A_size = A.shape[1] if T1 == "T" else A.shape[0]
            B_size = B.shape[0] if T2 == "T" else B.shape[1]

            C = _ein_zeros(A_size, B_size, name=f"chain_out{i}")
            ein.linalg.gemm(
                prefactors_AB[i], A, B, prefactors_C[i], C,
                trans_a=(T1 == "T"), trans_b=(T2 == "T"),
            )
            computed_tensors.append(C)
    except Exception as e:
        raise ValueError(
            f"Error in chain_gemm_einsums: {e}\n{i=}\n{A=}\n{B=}\n{T1=}\n{T2=}"
        )
    convert = (lambda t: t) if out == "tensor" else _mat
    if return_tensors is None:
        return convert(computed_tensors[-1])
    returned_tensors = []
    for i, r in enumerate(return_tensors):
        if r:
            returned_tensors.append(convert(computed_tensors[i + 1]))
    return returned_tensors


chain_gemm = chain_gemm_einsums


def build_sapt_jk_cache(
    wfn_dimer: core.Wavefunction,
    wfn_A: core.Wavefunction,
    wfn_B: core.Wavefunction,
    jk: core.JK,
    do_print: bool = True,
    external_potentials: dict = None,
) -> dict:
    r"""Construct the dimer-centered basis set (DCBS) cache of integrals and
    matrices for SAPT(DFT).

    Builds all one- and two-electron integrals needed for the electrostatics,
    exchange, and induction components of SAPT(DFT). Density matrices (Eq. 5,
    7), Coulomb/exchange matrices, nuclear potentials, and overlap integrals
    are computed and stored in the returned dictionary.

    .. math::

        \mathbf{P}^X = \mathbf{C}^{X,\text{occ}}(\mathbf{C}^{X,\text{occ}})^\dagger
        \quad (\text{Eq. 5})

    .. math::

        \mathbf{P}^{X,\text{vir}} = \mathbf{C}^{X,\text{vir}}(\mathbf{C}^{X,\text{vir}})^\dagger
        \quad (\text{Eq. 7})

    Parameters
    ----------
    wfn_dimer : core.Wavefunction
        Dimer supermolecular wavefunction.
    wfn_A : core.Wavefunction
        Monomer A wavefunction in the dimer-centered basis set (DCBS).
    wfn_B : core.Wavefunction
        Monomer B wavefunction in the dimer-centered basis set (DCBS).
    jk : core.JK
        Psi4 JK integral engine for computing Coulomb and exchange matrices.
    do_print : bool, optional
        Whether to print status output, by default True.
    external_potentials : dict, optional
        Dictionary of external potential objects keyed by ``'A'`` and ``'B'``.

    Returns
    -------
    dict
        Cache dictionary containing orbital coefficients, density matrices,
        Coulomb (``'J_A'``, ``'J_B'``, ``'J_O'``), exchange (``'K_A'``, ``'K_B'``,
        ``'K_O'``), nuclear potential (``'V_A'``, ``'V_B'``), overlap (``'S'``),
        orbital energies, and nuclear repulsion interaction energy.
    """
    core.print_out("\n  ==> Preparing SAPT Data Cache <== \n\n")
    jk.print_header()

    cache = {}
    cache["wfn_A"] = wfn_A
    cache["wfn_B"] = wfn_B

    # NOTE: scf_A from FISAPT0 and SAPT(DFT) wfn_A have slightly different
    # coefficients, so numerical exactness is not achieved everywhere, but
    # the pytests for final values are still quite robust

    # First grab the orbitals as psi4.core.Matrix objects
    cache["Cocc_A"] = wfn_A.Ca_subset("AO", "OCC")
    cache["Cocc_A"].name = "Cocc_A"
    cache["Cvir_A"] = wfn_A.Ca_subset("AO", "VIR")
    cache["Cvir_A"].name = "Cvir_A"

    cache["Cocc_B"] = wfn_B.Ca_subset("AO", "OCC")
    cache["Cocc_B"].name = "Cocc_B"
    cache["Cvir_B"] = wfn_B.Ca_subset("AO", "VIR")
    cache["Cvir_B"].name = "Cvir_B"

    cache["eps_occ_A"] = wfn_A.epsilon_a_subset("AO", "OCC")
    cache["eps_vir_A"] = wfn_A.epsilon_a_subset("AO", "VIR")
    cache["eps_occ_B"] = wfn_B.epsilon_a_subset("AO", "OCC")
    cache["eps_vir_B"] = wfn_B.epsilon_a_subset("AO", "VIR")

    # localization
    do_fsapt = core.get_option("SAPT", "SAPT_DFT_DO_FSAPT").upper() != "NONE"
    if do_fsapt:
        cache["Cfocc"] = wfn_dimer.Ca_subset("AO", "FROZEN_OCC")
        cache["eps_all"] = wfn_dimer.epsilon_a_subset("AO", "ALL")

        cache["Call"] = wfn_dimer.Ca_subset("AO", "ALL")
        cache["Cocc"] = wfn_dimer.Ca_subset("AO", "OCC")
        cache["Cvir"] = wfn_dimer.Ca_subset("AO", "VIR")

        cache["eps_occ"] = wfn_dimer.epsilon_a_subset("AO", "OCC")
        cache["eps_vir"] = wfn_dimer.epsilon_a_subset("AO", "VIR")

        cache["Caocc"] = wfn_dimer.Ca_subset("AO", "ACTIVE_OCC")
        cache["Cavir"] = wfn_dimer.Ca_subset("AO", "ACTIVE_VIR")
        cache["Cfvir"] = wfn_dimer.Ca_subset("AO", "FROZEN_VIR")

        cache["eps_focc"] = wfn_dimer.epsilon_a_subset("AO", "FROZEN_OCC")
        cache["eps_aocc"] = wfn_dimer.epsilon_a_subset("AO", "ACTIVE_OCC")
        cache["eps_avir"] = wfn_dimer.epsilon_a_subset("AO", "ACTIVE_VIR")
        cache["eps_fvir"] = wfn_dimer.epsilon_a_subset("AO", "FROZEN_VIR")

    # Build the densities as HF takes an extra "step", Eq. 5
    cache["D_A"] = chain_gemm_einsums([cache["Cocc_A"], cache["Cocc_A"]], ["N", "T"])
    cache["D_B"] = chain_gemm_einsums([cache["Cocc_B"], cache["Cocc_B"]], ["N", "T"])
    # Eq. 7
    cache["P_A"] = chain_gemm_einsums([cache["Cvir_A"], cache["Cvir_A"]], ["N", "T"])
    cache["P_B"] = chain_gemm_einsums([cache["Cvir_B"], cache["Cvir_B"]], ["N", "T"])

    # Potential ints - store as psi4.core.Matrix
    mints = core.MintsHelper(wfn_A.basisset())
    cache["V_A"] = mints.ao_potential()
    mints = core.MintsHelper(wfn_B.basisset())
    cache["V_B"] = mints.ao_potential()

    # External Potentials need to add to V_A and V_B. Note, external potential
    # "C" should not be used in this function for SAPT is evaluating the
    # interaction of A-B.
    if external_potentials:
        do_fsapt = core.get_option("SAPT", "SAPT_DFT_DO_FSAPT").upper() != "NONE"
        if external_potentials.get("A") is not None:
            ext_A = wfn_A.external_pot().computePotentialMatrix(wfn_A.basisset())
            cache["V_A"].add(ext_A)
            if do_fsapt:
                cache["VA_extern"] = ext_A
        if external_potentials.get("B") is not None:
            ext_B = wfn_B.external_pot().computePotentialMatrix(wfn_B.basisset())
            cache["V_B"].add(ext_B)
            if do_fsapt:
                cache["VB_extern"] = ext_B

    # Anything else we might need
    # S corresponds to the overlap matrix, S^{AO}
    cache["S"] = wfn_A.S().clone()
    cache["S"].name = "S"

    # J and K matrices
    jk.C_clear()

    # Normal J/K for Monomer A
    jk.C_left_add(wfn_A.Ca_subset("SO", "OCC"))
    jk.C_right_add(wfn_A.Ca_subset("SO", "OCC"))

    # Normal J/K for Monomer B
    jk.C_left_add(wfn_B.Ca_subset("SO", "OCC"))
    jk.C_right_add(wfn_B.Ca_subset("SO", "OCC"))

    DB_S_CA = chain_gemm_einsums([cache["D_B"], cache["S"], cache["Cocc_A"]])
    jk.C_left_add(DB_S_CA)
    jk.C_right_add(cache["Cocc_A"])

    jk.compute()

    # Clone them as the JK object will overwrite. Store as psi4.core.Matrix
    cache["J_A"] = jk.J()[0].clone()
    cache["K_A"] = jk.K()[0].clone()
    cache["J_B"] = jk.J()[1].clone()
    cache["K_B"] = jk.K()[1].clone()
    cache["J_O"] = jk.J()[2].clone()
    # K_O needs transpose
    K_O = jk.K()[2].clone().transpose()
    cache["K_O"] = core.Matrix.from_array(K_O.np)
    cache["K_O"].name = "K_O"

    monA_nr = wfn_A.molecule().nuclear_repulsion_energy()
    monB_nr = wfn_B.molecule().nuclear_repulsion_energy()
    dimer_nr = wfn_A.molecule().extract_subsets([1, 2]).nuclear_repulsion_energy()

    cache["extern_extern_IE"] = 0.0
    if external_potentials:
        dimer_nr += wfn_dimer.external_pot().computeNuclearEnergy(wfn_dimer.molecule())
        if external_potentials.get("A") is not None:
            monA_nr += wfn_A.external_pot().computeNuclearEnergy(wfn_A.molecule())
        if external_potentials.get("B") is not None:
            monB_nr += wfn_B.external_pot().computeNuclearEnergy(wfn_B.molecule())
        if (
            external_potentials.get("A") is not None
            and external_potentials.get("B") is not None
        ):
            cache["extern_extern_IE"] = (
                wfn_A.external_pot().computeExternExternInteraction(
                    wfn_B.external_pot()
                )
            )

    cache["nuclear_repulsion_energy"] = dimer_nr - monA_nr - monB_nr
    return cache


def electrostatics(cache: dict, do_print: bool = True) -> tuple[dict, float]:
    r"""Compute the first-order electrostatic interaction energy :math:`E^{(1)}_{\text{elst}}`.

    Evaluates the Coulombic interaction between unperturbed monomer charge
    distributions (Eq. 4 of Xie et al. 2022):

    .. math::

        E^{(1)}_{\text{elst}} = 2\mathbf{P}^A \cdot \mathbf{V}^B
        + 2\mathbf{P}^B \cdot \mathbf{V}^A
        + 4\mathbf{P}^B \cdot \mathbf{J}^A + V_{\text{nuc}}

    Parameters
    ----------
    cache : dict
        SAPT data cache from :func:`build_sapt_jk_cache`.
    do_print : bool, optional
        Whether to print the result, by default True.

    Returns
    -------
    tuple[dict, float]
        A dictionary ``{'Elst10,r': float}`` and the extern-extern
        interaction energy (zero if no external potentials).
    """
    if do_print:
        core.print_out("\n  ==> E10 Electrostatics <== \n\n")

    # Eq. 4
    Elst10 = 2.0 * _dot(cache["D_A"], cache["V_B"])
    Elst10 += 2.0 * _dot(cache["D_B"], cache["V_A"])
    Elst10 += 4.0 * _dot(cache["D_B"], cache["J_A"])
    Elst10 += cache["nuclear_repulsion_energy"]

    if do_print:
        core.print_out(print_sapt_var("Elst10,r ", Elst10, short=True))
        core.print_out("\n")

    # External Potentials interacting with each other (V_A_ext, V_B_ext)
    extern_extern_ie = 0
    if cache.get("extern_extern_IE"):
        extern_extern_ie = cache["extern_extern_IE"]
        core.print_out(print_sapt_var("Extern-Extern ", extern_extern_ie, short=True))
        core.print_out("\n")

    return {"Elst10,r": Elst10}, extern_extern_ie


def build_ind_pot(vars: dict) -> core.Matrix:
    r"""Build the induction potential in the MO basis for one monomer due to the other.

    Constructs :math:`\tilde{\boldsymbol{\omega}}^X` (Eq. 16 of Xie et al. 2022).
    By swapping A/B labels in ``vars``, the potential for either monomer can
    be computed.

    .. math::

        \tilde{\boldsymbol{\omega}}^X = (\mathbf{C}^{Y,\text{occ}})^\dagger \boldsymbol{\omega}^X \mathbf{C}^{Y,\text{vir}}

    Parameters
    ----------
    vars : dict
        Dictionary containing the matrices required for the induction
        potential build, including ``V_B``, ``J_B``, ``Cocc_A``, and ``Cvir_A``.

    Returns
    -------
    core.Matrix
        Induction potential in the occupied-virtual MO block.
    """
    w_B = _ein_clone(vars["V_B"], name="w_B")
    _axpy(2.0, vars["J_B"], w_B)
    return chain_gemm_einsums(
        [vars["Cocc_A"], w_B, vars["Cvir_A"]],
        ["T", "N", "N"],
    )


def build_exch_ind_pot_AB(vars: dict) -> core.Matrix:
    r"""Build the exchange-induction potential for monomer A due to monomer B.

    Constructs the exchange-induction operator in the MO basis following
    Eq. 17 of Xie et al. (2022), involving overlap-weighted density matrix
    products and Coulomb/exchange contractions.

    The :math:`S^2` exchange-induction energy for the A←B direction (Eq. 17):

    .. math::

        E^{(2)}_{\text{exch-ind}}(S^2)(A \leftarrow B)
          = 2\mathbf{x}^A \cdot \bigl(
            (\mathbf{C}^{A,\text{occ}})^\dagger
            \bigl[
              -\mathbf{K}^B
              - 2\mathbf{J}[\mathbf{O}]
              + \mathbf{K}[\mathbf{O}]
              + 2\mathbf{J}[\mathbf{P}^B \mathbf{S} \mathbf{O}]
              + \mathbf{S} \mathbf{P}^B
               \times (-\mathbf{h}^A
                 + \mathbf{S} \mathbf{P}^A \boldsymbol{\omega}^B
                 + \boldsymbol{\omega}^A \mathbf{P}^B \mathbf{S}
                 - \mathbf{K}[\mathbf{O}]^T)
              + (-\mathbf{h}^B
                 + \boldsymbol{\omega}^B \mathbf{P}^A \mathbf{S}
                 - \mathbf{K}[\mathbf{O}])
                \mathbf{P}^B \mathbf{S}
            \bigr]
            \mathbf{C}^{A,\text{vir}}
          \bigr)

    Parameters
    ----------
    vars : dict
        Dictionary of AO and MO intermediates required for the A<-B
        exchange-induction construction.

    Returns
    -------
    core.Matrix
        Exchange-induction potential for monomer A in the occupied-virtual
        MO block.
    """

    S = _ein(vars["S"], name="S")
    D_A = _ein(vars["D_A"], name="D_A")
    D_B = _ein(vars["D_B"], name="D_B")
    V_A = _ein(vars["V_A"], name="V_A")
    V_B = _ein(vars["V_B"], name="V_B")
    J_A = _ein(vars["J_A"], name="J_A")
    J_B = _ein(vars["J_B"], name="J_B")
    K_A = _ein(vars["K_A"], name="K_A")
    K_B = _ein(vars["K_B"], name="K_B")
    J_O = _ein(vars["J_O"], name="J_O")
    K_O = _ein(vars["K_O"], name="K_O")
    J_P_B = _ein(vars["J_P_B"], name="J_P_B")
    Cocc_A = _ein(vars["Cocc_A"], name="Cocc_A")
    Cvir_A = _ein(vars["Cvir_A"], name="Cvir_A")

    # Eq. 17, transcribed the way the equation reads, with no hoisting: S D_B
    # is shared by eight of these terms, D_B S by four and D_A S D_B S by two,
    # and finding those is the graph's job, not the caller's.
    terms = [
        (-1.0, [S, D_B, V_A], "NNN"),
        (-2.0, [S, D_B, J_A], "NNN"),
        (+1.0, [S, D_B, K_A], "NNN"),
        (+1.0, [S, D_B, S, D_A, V_B], "NNNNN"),
        (+2.0, [S, D_B, S, D_A, J_B], "NNNNN"),
        (+1.0, [S, D_B, V_A, D_B, S], "NNNNN"),
        (+2.0, [S, D_B, J_A, D_B, S], "NNNNN"),
        (-1.0, [S, D_B, K_O], "NNT"),
        (-1.0, [V_B, D_B, S], "NNN"),
        (-2.0, [J_B, D_B, S], "NNN"),
        (+1.0, [K_B, D_B, S], "NNN"),
        (+1.0, [V_B, D_A, S, D_B, S], "NNNNN"),
        (+2.0, [J_B, D_A, S, D_B, S], "NNNNN"),
        (-1.0, [K_O, D_B, S], "NNN"),
    ]

    # The result is written into a tensor allocated outside the block, since
    # the graph frees anything it owns once the last consumer has run.
    EX_A_MO = _ein_zeros(Cocc_A.shape[1], Cvir_A.shape[1], name="EX_A_MO")
    with graph_block("exch_ind_pot_AB") as blk:
        EX_A = blk.tensor(S.shape[0], S.shape[0], name="EX_A")
        chain_into(EX_A, [K_B], coef=-1.0, beta=0.0)
        _axpy(-2.0, J_O, EX_A)
        _axpy(1.0, K_O, EX_A)
        _axpy(2.0, J_P_B, EX_A)
        chain_sum(EX_A, terms, beta=1.0)
        chain_into(EX_A_MO, [Cocc_A, EX_A, Cvir_A], "TNN", beta=0.0, name="mo")
    return _mat(EX_A_MO)


def build_exch_ind_pot_BA(vars: dict) -> core.Matrix:
    r"""Build the exchange-induction potential for monomer B due to monomer A.

    Analogous to :func:`build_exch_ind_pot_AB` with A/B roles swapped,
    following Eq. 17 of Xie et al. (2022).

    Parameters
    ----------
    vars : dict
        Dictionary of AO and MO intermediates required for the B<-A
        exchange-induction construction.

    Returns
    -------
    core.Matrix
        Exchange-induction potential for monomer B in the occupied-virtual
        MO block.
    """

    S = _ein(vars["S"], name="S")
    D_A = _ein(vars["D_A"], name="D_A")
    D_B = _ein(vars["D_B"], name="D_B")
    V_A = _ein(vars["V_A"], name="V_A")
    V_B = _ein(vars["V_B"], name="V_B")
    J_A = _ein(vars["J_A"], name="J_A")
    J_B = _ein(vars["J_B"], name="J_B")
    K_A = _ein(vars["K_A"], name="K_A")
    K_B = _ein(vars["K_B"], name="K_B")
    J_O = _ein(vars["J_O"], name="J_O")
    K_O = _ein(vars["K_O"], name="K_O")
    J_P_A = _ein(vars["J_P_A"], name="J_P_A")
    Cocc_B = _ein(vars["Cocc_B"], name="Cocc_B")
    Cvir_B = _ein(vars["Cvir_B"], name="Cvir_B")

    # Eq. 17 with A and B swapped.  K_O is the mixed-occupied exchange matrix
    # and is not symmetric, so its two terms carry the transposes the A<-B
    # case does not.
    terms = [
        (-1.0, [S, D_A, V_B], "NNN"),
        (-2.0, [S, D_A, J_B], "NNN"),
        (+1.0, [S, D_A, K_B], "NNN"),
        (+1.0, [S, D_A, S, D_B, V_A], "NNNNN"),
        (+2.0, [S, D_A, S, D_B, J_A], "NNNNN"),
        (+1.0, [S, D_A, V_B, D_A, S], "NNNNN"),
        (+2.0, [S, D_A, J_B, D_A, S], "NNNNN"),
        (-1.0, [S, D_A, K_O], "NNN"),
        (-1.0, [V_A, D_A, S], "NNN"),
        (-2.0, [J_A, D_A, S], "NNN"),
        (+1.0, [K_A, D_A, S], "NNN"),
        (+1.0, [V_A, D_B, S, D_A, S], "NNNNN"),
        (+2.0, [J_A, D_B, S, D_A, S], "NNNNN"),
        (-1.0, [K_O, D_A, S], "TNN"),
    ]

    EX_B_MO = _ein_zeros(Cocc_B.shape[1], Cvir_B.shape[1], name="EX_B_MO")
    with graph_block("exch_ind_pot_BA") as blk:
        EX_B = blk.tensor(S.shape[0], S.shape[0], name="EX_B")
        chain_into(EX_B, [K_A], coef=-1.0, beta=0.0)
        _axpy(-2.0, J_O, EX_B)
        _axpy(1.0, K_O.T, EX_B)
        _axpy(2.0, J_P_A, EX_B)
        chain_sum(EX_B, terms, beta=1.0)
        chain_into(EX_B_MO, [Cocc_B, EX_B, Cvir_B], "TNN", beta=0.0, name="mo")
    return _mat(EX_B_MO)


def exchange(cache: dict, jk: core.JK, do_print: bool = True) -> dict:
    r"""Compute the first-order exchange energy :math:`E^{(1)}_{\text{exch}}`.

    Evaluates both the :math:`S^2` approximation (Eq. 6) and the
    :math:`S^\infty` (Eq. 9) first-order exchange energies from
    Xie et al. (2022).

    The :math:`S^2` approximation is:

    .. math::

        E^{(1)}_{\text{exch}}(S^2) = -2(\mathbf{P}^A \mathbf{S} \mathbf{P}^B \mathbf{S} \mathbf{P}^{A,\text{vir}}) \cdot \boldsymbol{\omega}^B
          - 2(\mathbf{P}^B \mathbf{S} \mathbf{P}^A \mathbf{S} \mathbf{P}^{B,\text{vir}}) \cdot \boldsymbol{\omega}^A
          - 2(\mathbf{P}^{A,\text{vir}} \mathbf{S} \mathbf{P}^B) \cdot \mathbf{K}[\mathbf{P}^A \mathbf{S} \mathbf{P}^{B,\text{vir}}]

    The :math:`S^\infty` exchange energy uses the full inverse overlap metric (Eq. 9):

    .. math::

        E^{(1)}_{\text{exch}} = -2\mathbf{P}^A \cdot \mathbf{K}^B
          + 2\mathbf{T}^{AB} \cdot (\mathbf{h}^A + \mathbf{h}^B)
          + 2\mathbf{T}^{AA} \cdot \mathbf{h}^B
          + 2\mathbf{T}^{BB} \cdot \mathbf{h}^A
          + 2\mathbf{T}^{BB} \cdot \mathbf{W}^{AB}
          + 2\mathbf{T}^{AA} \cdot \mathbf{W}^{AB}
          + 2\mathbf{T}^{BB} \cdot \mathbf{W}^{AA}
          + 2\mathbf{T}^{AB} \cdot \mathbf{W}^{AB}

    where the intermediates are (Eq. 8, 10):

    .. math::

        \boldsymbol{\omega}^X = 2\mathbf{J}^X + \mathbf{V}^X

        \mathbf{h}^X = \mathbf{V}^X + 2\mathbf{J}^X - \mathbf{K}^X

    Parameters
    ----------
    cache : dict
        SAPT data cache from :func:`build_sapt_jk_cache`.
    jk : core.JK
        JK integral engine for computing Coulomb and exchange matrices.
    do_print : bool, optional
        Whether to print the result, by default True.

    Returns
    -------
    dict
        Dictionary with keys ``'Exch10(S^2)'`` and ``'Exch10'`` mapping to
        the :math:`S^2` and :math:`S^\infty` exchange energies, respectively.
    """

    if do_print:
        core.print_out("\n  ==> E10 Exchange Einsums <== \n\n")

    # Eq. 10: h^A = V^A + 2*J^A - K^A
    h_A = _ein_clone(cache["V_A"], name="h_A")
    _axpy(2.0, cache["J_A"], h_A)
    _axpy(-1.0, cache["K_A"], h_A)

    # Eq. 10: h^B = V^B + 2*J^B - K^B
    h_B = _ein_clone(cache["V_B"], name="h_B")
    _axpy(2.0, cache["J_B"], h_B)
    _axpy(-1.0, cache["K_B"], h_B)

    # Eq. 8: omega^A = V^A + 2*J^A
    w_A = _ein_clone(cache["V_A"], name="w_A")
    _axpy(2.0, cache["J_A"], w_A)

    # Eq. 8: omega^B = V^B + 2*J^B
    w_B = _ein_clone(cache["V_B"], name="w_B")
    _axpy(2.0, cache["J_B"], w_B)

    # Build inverse exchange metric
    nocc_A = cache["Cocc_A"].shape[1]
    nocc_B = cache["Cocc_B"].shape[1]
    SAB = chain_gemm_einsums(
        [cache["Cocc_A"], cache["S"], cache["Cocc_B"]],
        ["T", "N", "N"],
    )

    num_occ = nocc_A + nocc_B

    Sab = core.Matrix(num_occ, num_occ)
    Sab.np[:nocc_A, nocc_A:] = SAB.np
    Sab.np[nocc_A:, :nocc_A] = SAB.np.T
    Sab.np[np.diag_indices_from(Sab.np)] += 1
    Sab.power(-1.0, 1.0e-14)
    Sab.np[np.diag_indices_from(Sab.np)] -= 1.0

    Tmo_AA = core.Matrix.from_array(Sab.np[:nocc_A, :nocc_A])
    Tmo_BB = core.Matrix.from_array(Sab.np[nocc_A:, nocc_A:])
    Tmo_AB = core.Matrix.from_array(Sab.np[:nocc_A, nocc_A:])

    T_AA = chain_gemm_einsums(
        [cache["Cocc_A"], Tmo_AA, cache["Cocc_A"]], ["N", "N", "T"], out="tensor"
    )
    T_BB = chain_gemm_einsums(
        [cache["Cocc_B"], Tmo_BB, cache["Cocc_B"]], ["N", "N", "T"], out="tensor"
    )
    T_AB = chain_gemm_einsums(
        [cache["Cocc_A"], Tmo_AB, cache["Cocc_B"]], ["N", "N", "T"], out="tensor"
    )

    S = cache["S"]
    D_A = cache["D_A"]
    P_A = cache["P_A"]
    D_B = cache["D_B"]
    P_B = cache["P_B"]

    # Compute the J and K matrices
    jk.C_clear()

    jk.C_left_add(core.Matrix.from_array(cache["Cocc_A"]))
    jk.C_right_add(chain_gemm_einsums([cache["Cocc_A"], Tmo_AA]))

    jk.C_left_add(core.Matrix.from_array(cache["Cocc_B"]))
    jk.C_right_add(chain_gemm_einsums([cache["Cocc_A"], Tmo_AB]))

    jk.C_left_add(core.Matrix.from_array(cache["Cocc_A"]))
    jk.C_right_add(chain_gemm_einsums([P_B, S, cache["Cocc_A"]]))
    # This also works... you can choose to form the density-like matrix either
    # way..., just remember that the C_right_add has an adjoint (transpose, and switch matmul order)
    # jk.C_left_add(core.Matrix.from_array(einsum_chain_gemm([D_A, S, cache['Cvir_B']])))
    # jk.C_right_add(core.Matrix.from_array(cache['Cvir_B']))
    jk.compute()

    JT_A, JT_AB, Jij = jk.J()
    KT_A, KT_AB, Kij = jk.K()

    # Eq. 6: E^(1)_exch(S^2) — three-term S^2 exchange
    Exch_s2 = 0.0

    # Save some intermediate tensors to avoid recomputation in the next
    # steps
    DA_S_DB_S_PA = chain_gemm_einsums([D_A, S, D_B, S, P_A], out="tensor")
    Exch_s2 -= 2.0 * _dot(w_B, DA_S_DB_S_PA)

    DB_S_DA_S_PB = chain_gemm_einsums([D_B, S, D_A, S, P_B], out="tensor")
    Exch_s2 -= 2.0 * _dot(w_A, DB_S_DA_S_PB)
    Exch_s2 -= 2.0 * _dot(Kij, chain_gemm_einsums([P_A, S, D_B], out="tensor"))

    if do_print:
        core.print_out(print_sapt_var("Exch10(S^2) ", Exch_s2, short=True))
        core.print_out("\n")

    # Eq. 9: E^(1)_exch(S^inf) — full inverse-overlap exchange
    Exch10 = 0.0
    h_AB = _ein_clone(h_A, name="h_A+h_B")
    _axpy(1.0, h_B, h_AB)

    JT_AB_e = _ein(JT_AB, name="JT_AB")
    KT_AB_e = _ein(KT_AB, name="KT_AB")
    G_AB = _ein_clone(JT_AB_e, name="JT_AB-KT_AB/2")
    _axpy(-0.5, KT_AB_e, G_AB)
    G_ABt = _ein_clone(JT_AB_e, name="JT_AB-KT_AB^T/2")
    _axpy(-0.5, KT_AB_e.T, G_ABt)
    G_A = _ein_clone(JT_A, name="JT_A-KT_A/2")
    _axpy(-0.5, KT_A, G_A)

    Exch10 -= 2.0 * _dot(D_A, cache["K_B"])
    Exch10 += 2.0 * _dot(T_AA, h_B)
    Exch10 += 2.0 * _dot(T_BB, h_A)
    Exch10 += 2.0 * _dot(T_AB, h_AB)
    Exch10 += 4.0 * _dot(T_BB, G_AB)
    Exch10 += 4.0 * _dot(T_AA, G_ABt)
    Exch10 += 4.0 * _dot(T_BB, G_A)
    Exch10 += 4.0 * _dot(T_AB, G_ABt)

    if do_print:
        core.set_variable("Exch10", Exch10)
        core.print_out(print_sapt_var("Exch10", Exch10, short=True))
        core.print_out("\n")

    return {"Exch10(S^2)": Exch_s2, "Exch10": Exch10}

def induction(
    cache: dict,
    jk: core.JK,
    do_print: bool = True,
    maxiter: int = 12,
    conv: float = 1.0e-8,
    do_response: bool = True,
    Sinf: bool = False,
    sapt_jk_B: core.JK | None = None,
) -> dict:
    r"""Compute second-order induction and exchange-induction energies.

    Evaluates the uncoupled and (optionally) coupled second-order induction
    energy :math:`E^{(2)}_{\text{ind}}` and exchange-induction energy
    :math:`E^{(2)}_{\text{exch-ind}}` from Xie et al. (2022).

    The induction energy for monomer A polarized by B is (Eq. 14):

    .. math::

        E^{(2)}_{\text{ind}}(A \leftarrow B) = 2\mathbf{x}^A \cdot \tilde{\boldsymbol{\omega}}^B

    where the induction potential :math:`\tilde{\omega}^B` is given by (Eq. 16):

    .. math::

        \tilde{\boldsymbol{\omega}}^A = (\mathbf{C}^{B,\text{occ}})^\dagger \boldsymbol{\omega}^A \mathbf{C}^{B,\text{vir}}

    and the uncoupled response amplitudes are (Eq. 20):

    .. math::

        (x^A)^a_r = -(\tilde{\omega}^B)^a_r / (\epsilon_r - \epsilon_a)

    For monomer B polarized by A, the formulas are analogous with A and B swapped.

    Parameters
    ----------
    cache : dict
        SAPT data cache from :func:`build_sapt_jk_cache`.
    jk : core.JK
        JK integral engine for Coulomb and exchange matrices.
    do_print : bool, optional
        Whether to print results, by default True.
    maxiter : int, optional
        Maximum CPSCF iterations for coupled induction, by default 12.
    conv : float, optional
        Convergence threshold for CPSCF solver, by default 1.0e-8.
    do_response : bool, optional
        Whether to compute coupled (CPSCF) induction, by default True.
    Sinf : bool, optional
        Whether to include :math:`S^\infty` exchange-induction, by default False.
    sapt_jk_B : core.JK or None, optional
        Separate JK object for monomer B, by default None (uses same as A).

    Returns
    -------
    dict
        Dictionary containing induction energies with keys such as
        ``'Ind20,u (A<-B)'``, ``'Ind20,u (A->B)'``, ``'Ind20,u'``,
        ``'Exch-Ind20,u (A<-B)'``, ``'Exch-Ind20,u (A->B)'``,
        ``'Exch-Ind20,u'``, and coupled variants (``'Ind20,r'``, etc.)
        when ``do_response=True``.
    """

    if do_print:
        core.print_out("\n  ==> E20 Induction Einsums <== \n\n")

    # Build Induction and Exchange-Induction potentials
    S = cache["S"]

    D_A = cache["D_A"]
    V_A = cache["V_A"]

    J_A = cache["J_A"]
    K_A = cache["K_A"]

    D_B = cache["D_B"]
    V_B = cache["V_B"]
    J_B = cache["J_B"]
    K_B = cache["K_B"]

    K_O = cache["K_O"]
    J_O = cache["J_O"]

    # Prepare JK calculations.  The three left-hand C matrices share the
    # D_B S and D_A S D_B S products, so they go into one graph and the
    # sharing is left to CSE; JK only sees them once the block has run.
    e_S = _ein(S, "S")
    e_DA = _ein(D_A, "D_A")
    e_DB = _ein(D_B, "D_B")
    e_CoA = _ein(cache["Cocc_A"], "Cocc_A")
    e_CoB = _ein(cache["Cocc_B"], "Cocc_B")

    DB_S_CA = _ein_zeros(e_S.shape[0], e_CoA.shape[1], name="DB_S_CA")
    DB_S_DA_S_CB = _ein_zeros(e_S.shape[0], e_CoB.shape[1], name="DB_S_DA_S_CB")
    DA_S_DB_S_CA = _ein_zeros(e_S.shape[0], e_CoA.shape[1], name="DA_S_DB_S_CA")
    with graph_block("induction_jk_C"):
        chain_into(DB_S_CA, [e_DB, e_S, e_CoA], "NNN", beta=0.0, name="DB_S_CA")
        chain_into(DB_S_DA_S_CB, [e_DB, e_S, e_DA, e_S, e_CoB], "NNNNN",
                   beta=0.0, name="DB_S_DA_S_CB")
        chain_into(DA_S_DB_S_CA, [e_DA, e_S, e_DB, e_S, e_CoA], "NNNNN",
                   beta=0.0, name="DA_S_DB_S_CA")

    jk.C_clear()

    jk.C_left_add(_mat(DB_S_CA))
    jk.C_right_add(_mat(cache["Cocc_A"]))

    jk.C_left_add(_mat(DB_S_DA_S_CB))
    jk.C_right_add(_mat(cache["Cocc_B"]))

    jk.C_left_add(_mat(DA_S_DB_S_CA))
    jk.C_right_add(_mat(cache["Cocc_A"]))

    jk.compute()

    J_Ot, J_P_B, J_P_A = jk.J()
    K_Ot, K_P_B, K_P_A = jk.K()

    # Save for later usage in find()
    cache["J_P_A"] = J_P_A.clone()
    cache["J_P_B"] = J_P_B.clone()

    # Eq. 17: exchange-induction potentials for A due to B and B due to A
    mapA = {
        "S": S,
        "J_O": J_O,
        "K_O": K_O,
        "Cocc_A": cache["Cocc_A"],
        "Cvir_A": cache["Cvir_A"],
        "D_A": D_A,
        "V_A": V_A,
        "J_A": J_A,
        "K_A": K_A,
        "J_P_A": J_P_A,
        "Cocc_B": cache["Cocc_B"],
        "Cvir_B": cache["Cvir_B"],
        "D_B": D_B,
        "V_B": V_B,
        "J_B": J_B,
        "K_B": K_B,
        "J_P_B": J_P_B,
    }
    EX_A_MO = build_exch_ind_pot_AB(mapA)
    EX_B_MO = build_exch_ind_pot_BA(mapA)

    # Eq. 16: induction potential omega_B in MO basis of A
    w_B_MOA = build_ind_pot(
        {
            "V_B": V_B,
            "J_B": J_B,
            "Cocc_A": cache["Cocc_A"],
            "Cvir_A": cache["Cvir_A"],
        }
    )
    w_B_MOA.name = "w_B_MOA"
    # Eq. 16: induction potential omega_A in MO basis of B
    w_A_MOB = build_ind_pot(
        {
            "V_B": V_A,
            "J_B": J_A,
            "Cocc_A": cache["Cocc_B"],
            "Cvir_A": cache["Cvir_B"],
        }
    )
    w_A_MOB.name = "w_A_MOB"

    # Do uncoupled induction calculations
    core.print_out("   => Uncoupled Induction <= \n\n")

    # Create uncoupled response vectors by element-wise division
    unc_x_B_MOA = w_B_MOA.clone()
    unc_x_A_MOB = w_A_MOB.clone()

    eps_occ_A = cache["eps_occ_A"]
    eps_vir_A = cache["eps_vir_A"]
    eps_occ_B = cache["eps_occ_B"]
    eps_vir_B = cache["eps_vir_B"]

    # Eq. 20
    unc_x_B_MOA.np[:] /= eps_occ_A.np[:, None] - eps_vir_A.np[None, :]
    unc_x_A_MOB.np[:] /= eps_occ_B.np[:, None] - eps_vir_B.np[None, :]

    # Eq. 14: E^(2)_ind(A<-B) = 2 * x^A . omega_tilde^B
    unc_ind_ab = 2.0 * _dot(unc_x_B_MOA, w_B_MOA)
    unc_ind_ba = 2.0 * _dot(unc_x_A_MOB, w_A_MOB)
    unc_indexch_ab = 2.0 * _dot(unc_x_B_MOA, EX_A_MO)
    unc_indexch_ba = 2.0 * _dot(unc_x_A_MOB, EX_B_MO)

    ret = {}
    ret["Ind20,u (A<-B)"] = unc_ind_ab
    ret["Ind20,u (A->B)"] = unc_ind_ba
    ret["Ind20,u"] = unc_ind_ab + unc_ind_ba
    ret["Exch-Ind20,u (A<-B)"] = unc_indexch_ab
    ret["Exch-Ind20,u (A->B)"] = unc_indexch_ba
    ret["Exch-Ind20,u"] = unc_indexch_ba + unc_indexch_ab

    plist = [
        "Ind20,u (A<-B)",
        "Ind20,u (A->B)",
        "Ind20,u",
        "Exch-Ind20,u (A<-B)",
        "Exch-Ind20,u (A->B)",
        "Exch-Ind20,u",
    ]

    if do_print:
        for name in plist:
            core.print_out(print_sapt_var(name, ret[name], short=True))
            core.print_out("\n")

    # Exch-Ind without S^2 (Sinf calculations)
    if Sinf:
        nocc_A = cache["Cocc_A"].shape[1]
        nocc_B = cache["Cocc_B"].shape[1]
        SAB = core.triplet(
            cache["Cocc_A"], cache["S"], cache["Cocc_B"], True, False, False
        )
        num_occ = nocc_A + nocc_B

        Sab = core.Matrix(num_occ, num_occ)
        Sab.np[:nocc_A, nocc_A:] = SAB.np
        Sab.np[nocc_A:, :nocc_A] = SAB.np.T
        Sab.np[np.diag_indices_from(Sab.np)] += 1
        Sab.power(-1.0, 1.0e-14)

        Tmo_AA = core.Matrix.from_array(Sab.np[:nocc_A, :nocc_A])
        Tmo_BB = core.Matrix.from_array(Sab.np[nocc_A:, nocc_A:])
        Tmo_AB = core.Matrix.from_array(Sab.np[:nocc_A, nocc_A:])

        T_A = core.triplet(cache["Cocc_A"], Tmo_AA, cache["Cocc_A"], False, False, True)
        T_B = core.triplet(cache["Cocc_B"], Tmo_BB, cache["Cocc_B"], False, False, True)
        T_AB = core.triplet(
            cache["Cocc_A"], Tmo_AB, cache["Cocc_B"], False, False, True
        )

        sT_A = core.Matrix.chain_dot(
            cache["Cvir_A"],
            unc_x_B_MOA,
            Tmo_AA,
            cache["Cocc_A"],
            trans=[False, True, False, True],
        )
        sT_B = core.Matrix.chain_dot(
            cache["Cvir_B"],
            unc_x_A_MOB,
            Tmo_BB,
            cache["Cocc_B"],
            trans=[False, True, False, True],
        )
        sT_AB = core.Matrix.chain_dot(
            cache["Cvir_A"],
            unc_x_B_MOA,
            Tmo_AB,
            cache["Cocc_B"],
            trans=[False, True, False, True],
        )
        sT_BA = core.Matrix.chain_dot(
            cache["Cvir_B"],
            unc_x_A_MOB,
            Tmo_AB,
            cache["Cocc_A"],
            trans=[False, True, True, True],
        )

        jk.C_clear()

        jk.C_left_add(core.Matrix.chain_dot(cache["Cocc_A"], Tmo_AA))
        jk.C_right_add(cache["Cocc_A"])

        jk.C_left_add(core.Matrix.chain_dot(cache["Cocc_B"], Tmo_BB))
        jk.C_right_add(cache["Cocc_B"])

        jk.C_left_add(core.Matrix.chain_dot(cache["Cocc_A"], Tmo_AB))
        jk.C_right_add(cache["Cocc_B"])

        jk.compute()

        J_AA_inf, J_BB_inf, J_AB_inf = jk.J()
        K_AA_inf, K_BB_inf, K_AB_inf = jk.K()

        # A <- B
        EX_AA_inf = V_B.clone()
        EX_AA_inf.axpy(
            -1.00, core.Matrix.chain_dot(S, T_AB, V_B, trans=[False, True, False])
        )
        EX_AA_inf.axpy(-1.00, core.Matrix.chain_dot(S, T_B, V_B))
        EX_AA_inf.axpy(2.00, J_AB_inf)
        EX_AA_inf.axpy(
            -2.00, core.Matrix.chain_dot(S, T_AB, J_AB_inf, trans=[False, True, False])
        )
        EX_AA_inf.axpy(-2.00, core.Matrix.chain_dot(S, T_B, J_AB_inf))
        EX_AA_inf.axpy(2.00, J_BB_inf)
        EX_AA_inf.axpy(
            -2.00, core.Matrix.chain_dot(S, T_AB, J_BB_inf, trans=[False, True, False])
        )
        EX_AA_inf.axpy(-2.00, core.Matrix.chain_dot(S, T_B, J_BB_inf))
        EX_AA_inf.axpy(-1.00, K_AB_inf.transpose())
        EX_AA_inf.axpy(
            1.00, core.Matrix.chain_dot(S, T_AB, K_AB_inf, trans=[False, True, True])
        )
        EX_AA_inf.axpy(
            1.00, core.Matrix.chain_dot(S, T_B, K_AB_inf, trans=[False, False, True])
        )
        EX_AA_inf.axpy(-1.00, K_BB_inf)
        EX_AA_inf.axpy(
            1.00, core.Matrix.chain_dot(S, T_AB, K_BB_inf, trans=[False, True, False])
        )
        EX_AA_inf.axpy(1.00, core.Matrix.chain_dot(S, T_B, K_BB_inf))

        EX_AB_inf = V_A.clone()
        EX_AB_inf.axpy(
            -1.00, core.Matrix.chain_dot(S, T_AB, V_A, trans=[False, True, False])
        )
        EX_AB_inf.axpy(-1.00, core.Matrix.chain_dot(S, T_B, V_A))
        EX_AB_inf.axpy(2.00, J_AA_inf)
        EX_AB_inf.axpy(
            -2.00, core.Matrix.chain_dot(S, T_AB, J_AA_inf, trans=[False, True, False])
        )
        EX_AB_inf.axpy(-2.00, core.Matrix.chain_dot(S, T_B, J_AA_inf))
        EX_AB_inf.axpy(2.00, J_AB_inf)
        EX_AB_inf.axpy(
            -2.00, core.Matrix.chain_dot(S, T_AB, J_AB_inf, trans=[False, True, False])
        )
        EX_AB_inf.axpy(-2.00, core.Matrix.chain_dot(S, T_B, J_AB_inf))
        EX_AB_inf.axpy(-1.00, K_AA_inf)
        EX_AB_inf.axpy(
            1.00, core.Matrix.chain_dot(S, T_AB, K_AA_inf, trans=[False, True, False])
        )
        EX_AB_inf.axpy(1.00, core.Matrix.chain_dot(S, T_B, K_AA_inf))
        EX_AB_inf.axpy(-1.00, K_AB_inf)
        EX_AB_inf.axpy(
            1.00, core.Matrix.chain_dot(S, T_AB, K_AB_inf, trans=[False, True, False])
        )
        EX_AB_inf.axpy(1.00, core.Matrix.chain_dot(S, T_B, K_AB_inf))

        # B <- A
        EX_BB_inf = V_A.clone()
        EX_BB_inf.axpy(-1.00, core.Matrix.chain_dot(S, T_AB, V_A))
        EX_BB_inf.axpy(-1.00, core.Matrix.chain_dot(S, T_A, V_A))
        EX_BB_inf.axpy(2.00, J_AB_inf)
        EX_BB_inf.axpy(-2.00, core.Matrix.chain_dot(S, T_AB, J_AB_inf))
        EX_BB_inf.axpy(-2.00, core.Matrix.chain_dot(S, T_A, J_AB_inf))
        EX_BB_inf.axpy(2.00, J_AA_inf)
        EX_BB_inf.axpy(-2.00, core.Matrix.chain_dot(S, T_AB, J_AA_inf))
        EX_BB_inf.axpy(-2.00, core.Matrix.chain_dot(S, T_A, J_AA_inf))
        EX_BB_inf.axpy(-1.00, K_AB_inf)
        EX_BB_inf.axpy(1.00, core.Matrix.chain_dot(S, T_AB, K_AB_inf))
        EX_BB_inf.axpy(1.00, core.Matrix.chain_dot(S, T_A, K_AB_inf))
        EX_BB_inf.axpy(-1.00, K_AA_inf)
        EX_BB_inf.axpy(1.00, core.Matrix.chain_dot(S, T_AB, K_AA_inf))
        EX_BB_inf.axpy(1.00, core.Matrix.chain_dot(S, T_A, K_AA_inf))

        EX_BA_inf = V_B.clone()
        EX_BA_inf.axpy(-1.00, core.Matrix.chain_dot(S, T_AB, V_B))
        EX_BA_inf.axpy(-1.00, core.Matrix.chain_dot(S, T_A, V_B))
        EX_BA_inf.axpy(2.00, J_BB_inf)
        EX_BA_inf.axpy(-2.00, core.Matrix.chain_dot(S, T_AB, J_BB_inf))
        EX_BA_inf.axpy(-2.00, core.Matrix.chain_dot(S, T_A, J_BB_inf))
        EX_BA_inf.axpy(2.00, J_AB_inf)
        EX_BA_inf.axpy(-2.00, core.Matrix.chain_dot(S, T_AB, J_AB_inf))
        EX_BA_inf.axpy(-2.00, core.Matrix.chain_dot(S, T_A, J_AB_inf))
        EX_BA_inf.axpy(-1.00, K_BB_inf)
        EX_BA_inf.axpy(1.00, core.Matrix.chain_dot(S, T_AB, K_BB_inf))
        EX_BA_inf.axpy(1.00, core.Matrix.chain_dot(S, T_A, K_BB_inf))
        EX_BA_inf.axpy(-1.00, K_AB_inf.transpose())
        EX_BA_inf.axpy(
            1.00, core.Matrix.chain_dot(S, T_AB, K_AB_inf, trans=[False, False, True])
        )
        EX_BA_inf.axpy(
            1.00, core.Matrix.chain_dot(S, T_A, K_AB_inf, trans=[False, False, True])
        )

        unc_ind_ab_total = 2.0 * (
            sT_A.vector_dot(EX_AA_inf) + sT_AB.vector_dot(EX_AB_inf)
        )
        unc_ind_ba_total = 2.0 * (
            sT_B.vector_dot(EX_BB_inf) + sT_BA.vector_dot(EX_BA_inf)
        )
        unc_indexch_ab_inf = unc_ind_ab_total - unc_ind_ab
        unc_indexch_ba_inf = unc_ind_ba_total - unc_ind_ba

        ret["Exch-Ind20,u (A<-B) (S^inf)"] = unc_indexch_ab_inf
        ret["Exch-Ind20,u (A->B) (S^inf)"] = unc_indexch_ba_inf
        ret["Exch-Ind20,u (S^inf)"] = unc_indexch_ba_inf + unc_indexch_ab_inf

        if do_print:
            for name in plist[3:]:
                name = name + " (S^inf)"

                core.print_out(print_sapt_var(name, ret[name], short=True))
                core.print_out("\n")

    # Do coupled induction calculations
    if do_response:
        core.print_out("\n   => Coupled Induction <= \n\n")

        cphf_r_convergence = core.get_option("SAPT", "CPHF_R_CONVERGENCE")
        x_B_MOA, x_A_MOB = _sapt_cpscf_solve(
            cache,
            jk,
            w_B_MOA.np,
            w_A_MOB.np,
            maxiter,
            cphf_r_convergence,
            sapt_jk_B=sapt_jk_B,
        )
        x_B_MOA = core.Matrix.from_array(x_B_MOA)
        x_A_MOB = core.Matrix.from_array(x_A_MOB)

        ind_ab = 2.0 * _dot(x_B_MOA, w_B_MOA)
        ind_ba = 2.0 * _dot(x_A_MOB, w_A_MOB)
        indexch_ab = 2.0 * _dot(x_B_MOA, EX_A_MO)
        indexch_ba = 2.0 * _dot(x_A_MOB, EX_B_MO)

        ret["Ind20,r (A<-B)"] = ind_ab
        ret["Ind20,r (A->B)"] = ind_ba
        ret["Ind20,r"] = ind_ab + ind_ba
        ret["Exch-Ind20,r (A<-B)"] = indexch_ab
        ret["Exch-Ind20,r (A->B)"] = indexch_ba
        ret["Exch-Ind20,r"] = indexch_ba + indexch_ab

        if do_print:
            core.print_out("\n")
            for name in plist:
                name = name.replace(",u", ",r")
                core.print_out(print_sapt_var(name, ret[name], short=True))
                core.print_out("\n")

        # Exch-Ind without S^2
        if Sinf:
            cT_A = core.Matrix.chain_dot(
                cache["Cvir_A"],
                x_B_MOA,
                Tmo_AA,
                cache["Cocc_A"],
                trans=[False, True, False, True],
            )
            cT_B = core.Matrix.chain_dot(
                cache["Cvir_B"],
                x_A_MOB,
                Tmo_BB,
                cache["Cocc_B"],
                trans=[False, True, False, True],
            )
            cT_AB = core.Matrix.chain_dot(
                cache["Cvir_A"],
                x_B_MOA,
                Tmo_AB,
                cache["Cocc_B"],
                trans=[False, True, False, True],
            )
            cT_BA = core.Matrix.chain_dot(
                cache["Cvir_B"],
                x_A_MOB,
                Tmo_AB,
                cache["Cocc_A"],
                trans=[False, True, True, True],
            )

            ind_ab_total = 2.0 * (
                cT_A.vector_dot(EX_AA_inf) + cT_AB.vector_dot(EX_AB_inf)
            )
            ind_ba_total = 2.0 * (
                cT_B.vector_dot(EX_BB_inf) + cT_BA.vector_dot(EX_BA_inf)
            )
            indexch_ab_inf = ind_ab_total - ind_ab
            indexch_ba_inf = ind_ba_total - ind_ba

            ret["Exch-Ind20,r (A<-B) (S^inf)"] = indexch_ab_inf
            ret["Exch-Ind20,r (A->B) (S^inf)"] = indexch_ba_inf
            ret["Exch-Ind20,r (S^inf)"] = indexch_ba_inf + indexch_ab_inf

            if do_print:
                for name in plist[3:]:
                    name = name.replace(",u", ",r") + " (S^inf)"

                    core.print_out(print_sapt_var(name, ret[name], short=True))
                    core.print_out("\n")

    return ret


@_without_vv10_response
def _sapt_cpscf_solve(
    cache: dict,
    jk: core.JK,
    rhsA: np.ndarray,
    rhsB: np.ndarray,
    maxiter: int,
    conv: float,
    sapt_jk_B: core.JK | None = None,
) -> list:
    r"""Solve the coupled-perturbed SCF (CPSCF) equations for SAPT induction.

    Implements the coupled-perturbed Kohn-Sham (CPKS) or Hartree-Fock (CPHF)
    equations using a conjugate-gradient solver. The CPSCF response
    vectors :math:`\mathbf{x}^A` and :math:`\mathbf{x}^B` satisfy (Eq. 21-26
    of Xie et al. 2022):

    .. math::

        \mathbf{H}^{(1)} \mathbf{x}^A = \mathbf{\omega}^{B}

    and
    .. math::

        \mathbf{H}^{(1)} \mathbf{x}^B = \mathbf{\omega}^{A}

    where :math:`\mathbf{H}^{(1)}` includes exchange-correlation
    and exact exchange contributions.

    Parameters
    ----------
    cache : dict
        SAPT data cache containing wavefunctions and orbital energies.
    jk : core.JK
        JK integral engine for monomer A.
    rhsA : np.ndarray
        Right-hand side vector for monomer A response (:math:`-\tilde{\omega}^B`).
    rhsB : np.ndarray
        Right-hand side vector for monomer B response (:math:`-\tilde{\omega}^A`).
    maxiter : int
        Maximum number of CPSCF iterations.
    conv : float
        Convergence threshold (relative residual norm).
    sapt_jk_B : core.JK or None, optional
        Separate JK object for monomer B, by default None (uses same as A).

    Returns
    -------
    list
        Converged response vectors ``[x_A, x_B]`` as numpy arrays.
    """

    cache["wfn_A"].set_jk(jk)
    if sapt_jk_B:
        cache["wfn_B"].set_jk(sapt_jk_B)
    else:
        cache["wfn_B"].set_jk(jk)

    if core.get_global_option("CUEST_DEVICE_CG"):
        matrices = solve_device_sapt_response(
            [cache["wfn_A"], cache["wfn_B"]], [rhsA, rhsB], maxiter, conv
        )
        return [matrix.np.copy() for matrix in matrices]

    def setup_P_X(eps_occ, eps_vir, name="P_X"):
        # P_X[i, a] = eps_occ[i] - eps_vir[a]: a single einsums outer sum,
        # where v1 needed two tensor contractions against vectors of ones.
        P_X = _ein_zeros(eps_occ.shape[0], eps_vir.shape[0], name=name)
        ein.linalg.outer_sum(
            P_X,
            [_ein(eps_occ, name="eps_occ"), _ein(eps_vir, name="eps_vir")],
            [1.0, -1.0],
        )
        return P_X

    # Make a preconditioner function
    P_A = setup_P_X(cache["eps_occ_A"], cache["eps_vir_A"])
    P_B = setup_P_X(cache["eps_occ_B"], cache["eps_vir_B"])

    # Preconditioner function
    def apply_precon(x_vec, act_mask):
        if act_mask[0]:
            pA = x_vec[0].copy()
            pA /= P_A
        else:
            pA = False

        if act_mask[1]:
            pB = x_vec[1].copy()
            pB /= P_B
        else:
            pB = False
        return [pA, pB]

    # Hx function
    def hessian_vec(x_vec, act_mask):
        # NOTE: to fully convert induction to einsums here, would need to
        # re-write cphf_HX, onel_Hx, and twoel_Hx functions in
        # libscf_solver/uhf.cc
        if act_mask[0]:
            xA = cache["wfn_A"].cphf_Hx([core.Matrix.from_array(x_vec[0])])[0].np
        else:
            xA = False

        if act_mask[1]:
            xB = cache["wfn_B"].cphf_Hx([core.Matrix.from_array(x_vec[1])])[0].np
        else:
            xB = False

        return [xA, xB]

    # Manipulate the printing
    sep_size = 51
    core.print_out("   " + ("-" * sep_size) + "\n")
    core.print_out("   " + "SAPT Coupled Induction Solver".center(sep_size) + "\n")
    core.print_out("   " + ("-" * sep_size) + "\n")
    core.print_out("    Maxiter             = %11d\n" % maxiter)
    core.print_out("    Convergence         = %11.3E\n" % conv)
    core.print_out("   " + ("-" * sep_size) + "\n")

    tstart = time.time()
    core.print_out(
        "     %4s %12s     %12s     %9s\n" % ("Iter", "(A<-B)", "(B->A)", "Time [s]")
    )
    core.print_out("   " + ("-" * sep_size) + "\n")

    start_resid = [_dot(rhsA, rhsA), _dot(rhsB, rhsB)]

    def pfunc(niter, x_vec, r_vec):
        if niter == 0:
            niter = "Guess"
        else:
            niter = "%5d" % niter
        # Compute IndAB
        valA = (_dot(r_vec[0], r_vec[0]) / start_resid[0]) ** 0.5
        if valA < conv:
            cA = "*"
        else:
            cA = " "

        # Compute IndBA
        valB = (_dot(r_vec[1], r_vec[1]) / start_resid[1]) ** 0.5
        if valB < conv:
            cB = "*"
        else:
            cB = " "

        core.print_out(
            "    %5s %15.6e%1s %15.6e%1s %9d\n"
            % (niter, valA, cA, valB, cB, time.time() - tstart)
        )
        return [valA, valB]

    # Compute the solver
    vecs, resid = solvers.cg_solver_ein(
        [rhsA, rhsB],
        hessian_vec,
        apply_precon,
        maxiter=maxiter,
        rcond=conv,
        printlvl=0,
        printer=pfunc,
    )
    core.print_out("   " + ("-" * sep_size) + "\n")

    return vecs

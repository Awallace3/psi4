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

import contextlib
import os

import numpy as np

from psi4 import core

from ... import p4util
from ...constants import constants
from ...p4util.exceptions import ValidationError
from ..empirical_disp import edisp_interaction_energy
from .. import proc_util
from ..dft import build_superfunctional
from ..proc import (
    _set_external_potentials_to_wavefunction,
    run_scf,
    scf_helper,
    validate_external_potential,
)
from . import (
    sapt_jk_terms,
    sapt_mp2_terms,
    sapt_sf_terms,
    saptdft_fisapt,
)
from .sapt_util import (
    print_sapt_dft_summary,
    print_sapt_hf_induction_summary,
    print_sapt_hf_summary,
    sapt_hf_segment_variables,
    print_sapt_var,
)
import qcelemental as qcel
from ...p4util.exceptions import ConvergenceError

try:
    import einsums as ein
    from . import (
        sapt_jk_terms_ein,
        sapt_mp2_terms_ein,
    )

    einsums_available = True
except ImportError:
    einsums_available = False


# Only export the run_ scripts
__all__ = ["run_sapt_dft", "sapt_dft", "run_sf_sapt"]

# A user-supplied SAPT_DFT_GRAC_SHIFT_A/B at or below this value switches GRAC
# off for that monomer. A real shift (IP + HOMO) is rejected by
# compute_GRAC_shift unless -1 < shift < 1, so the sentinel cannot collide
# with a physical value.
GRAC_SHIFT_DISABLED = -1.0


def _validate_einsums_dispersion(do_dft, do_disp, fsapt_type, use_einsums):
    """Guard both public entrypoints using their effective computational mode."""
    python_disp = core.get_option("SAPT", "SAPT_DFT_MP2_DISP_ALG") == "EINSUMS"
    if not python_disp:
        return
    if not use_einsums:
        raise ValidationError("Einsums dispersion requires SAPT_DFT_MP2_DISP_ALG=EINSUMS "
                              "and SAPT_DFT_USE_EINSUMS=true with Einsums2 available.")
    if (do_dft or not do_disp or core.get_option("SAPT", "SAPT_DFT_D4_IE")
            or core.get_option("SAPT", "SAPT_DFT_D3_IE")):
        raise ValidationError("EINSUMS dispersion requires SAPT_DFT_FUNCTIONAL=HF "
                              "and ordinary SAPT_DFT_DO_DISP=true (not D3/D4/FDDS).")
    if fsapt_type != "NONE":
        raise ValidationError("EINSUMS scalar dispersion does not yet support F-SAPT. "
                              "Keep the existing CPU fragment route explicitly selected.")
    if core.get_option("SAPT", "DO_DISP_EXCH_SINF"):
        raise ValidationError("EINSUMS dispersion does not support DO_DISP_EXCH_SINF.")
    if core.get_option("SAPT", "SAPT_DFT_EINSUMS_DISP_BLOCK") < 1:
        raise ValidationError("SAPT_DFT_EINSUMS_DISP_BLOCK must be positive.")


def _automatic_cuda_dispersion(do_dft, do_disp, fsapt_type, use_einsums,
                               provider_factory, external_potentials=None, block_size=24,
                               *, factor_cache_bytes=0):
    """Select the explicit cuEST/CUDA continuation, never a CPU factor fallback."""
    if type(factor_cache_bytes) is not int or factor_cache_bytes < 0:
        raise ValidationError("CUDA dispersion factor cache budget must be a nonnegative integer.")
    selected = (core.get_global_option("USE_CUEST") and not do_dft and do_disp
                and not core.get_option("SAPT", "SAPT_DFT_D3_IE")
                and not core.get_option("SAPT", "SAPT_DFT_D4_IE"))
    if factor_cache_bytes and not selected:
        raise ValidationError("A positive CUDA dispersion factor cache budget requires automatic cuEST HF dispersion.")
    if selected and provider_factory is not None and not callable(provider_factory):
        raise ValidationError("cuda_provider_factory must be callable when explicitly provided.")
    if selected:
        if core.get_global_option("CUEST_MIXED_PRECISION"):
            raise ValidationError("Automatic cuEST HF dispersion requires native FP64: set CUEST_MIXED_PRECISION=false.")
        if core.get_option("SAPT", "DO_DISP_EXCH_SINF"):
            raise ValidationError("Automatic cuEST HF dispersion does not support S-inf exchange-dispersion.")
        if fsapt_type != "NONE":
            if (fsapt_type not in ("SAPTDFT", "FISAPT")
                    or core.get_option("SAPT", "SAPT_DFT_INDUCTION_TYPE") not in ("CPHF", "CPKS")
                    or str(core.get_option("FISAPT", "FISAPT_LINK_ASSIGNMENT")).upper() != "C"
                    or not core.get_option("FISAPT", "FISAPT_FSAPT_IND_RESPONSE")
                    or any(core.get_option("FISAPT", key) for key in (
                        "SSAPT0_SCALE", "FISAPT_EXCH_PARPERP"))):
                raise ValidationError("Automatic cuEST FISAPT currently requires C-assignment, "
                                      "coupled HF induction, no SSAPT0 or parallel/perpendicular exchange.")
        if not use_einsums:
            raise ValidationError("Automatic cuEST HF dispersion currently requires Einsums2 SAPT cache support.")
        if type(block_size) is not int or block_size < 1:
            raise ValidationError("CUDA dispersion block size must be a positive integer.")
    return selected


def _select_cuest_df_mode_upfront(
    sapt_dimer, *, do_disp, do_fsapt, use_cuda_dispersion, memory_limit_bytes=None
):
    """Pre-compute cached cuEST DF VRAM requirements BEFORE any SCF/JK plan is built.

    If cached DF will not fit comfortably across all required stages (SCF, Phase 1
    JKFIT DFMO alongside sapt_jk, and Phase 2 RIFIT DFMO), selects
    CUEST_DF_INTEGRAL_DIRECT=True up-front so every stage uses integral-direct
    consistently. Otherwise locks CUEST_DF_INTEGRAL_DIRECT=False up-front so no
    downstream stage can silently switch mid-run.
    """
    if not core.get_global_option("USE_CUEST"):
        return
    if (core.get_option("SCF", "CUEST_J_BUILD") != "DF"
            or core.get_option("SCF", "CUEST_K_BUILD") != "DF"):
        return
    if (core.has_global_option_changed("CUEST_DF_INTEGRAL_DIRECT")
            or core.has_option_changed("SCF", "CUEST_DF_INTEGRAL_DIRECT")):
        return
    if core.get_option("SCF", "CUEST_DEVICE_CG"):
        return
    if not hasattr(core, "cuest_estimate_df_plan_memory"):
        return
    if sapt_dimer.point_group().symbol() != "c1":
        return

    basis_name = core.get_global_option("BASIS")
    primary = core.BasisSet.build(sapt_dimer, "ORBITAL", basis_name)
    jkfit = core.BasisSet.build(
        sapt_dimer, "DF_BASIS_SCF", core.get_option("SCF", "DF_BASIS_SCF"), "JKFIT", basis_name
    )
    if not jkfit.has_puream():
        return
    jk_scf = core.cuest_estimate_df_plan_memory(primary, jkfit)
    if not jk_scf.get("integral_direct_supported") or int(jk_scf.get("free_device_bytes", 0)) <= 0:
        return
    avail = int(jk_scf["free_device_bytes"])
    if memory_limit_bytes is not None:
        avail = min(avail, int(memory_limit_bytes))

    jk_scf_p = int(jk_scf["persistent_device_bytes"])
    jk_scf_t = int(jk_scf["temporary_device_bytes"])
    max_persist = jk_scf_p
    max_peak = jk_scf_p + jk_scf_t

    if use_cuda_dispersion:
        if do_fsapt:
            jk_dfmo = core.cuest_estimate_df_plan_memory(primary, jkfit, False, 0.0)
            p1_persist = jk_scf_p + int(jk_dfmo["persistent_device_bytes"])
            p1_peak = p1_persist + int(jk_dfmo["temporary_device_bytes"])
            max_persist = max(max_persist, p1_persist)
            max_peak = max(max_peak, p1_peak)
        if do_disp:
            rifit = core.BasisSet.build(
                sapt_dimer, "DF_BASIS_MP2", core.get_option("DFMP2", "DF_BASIS_MP2"), "RIFIT", basis_name
            )
            if rifit.has_puream():
                ri_dfmo = core.cuest_estimate_df_plan_memory(primary, rifit, False, 0.0)
                p2_persist = int(ri_dfmo["persistent_device_bytes"])
                p2_peak = p2_persist + int(ri_dfmo["temporary_device_bytes"])
                max_persist = max(max_persist, p2_persist)
                max_peak = max(max_peak, p2_peak)

    need_direct = (max_peak > int(0.80 * avail)) or (max_persist > int(0.60 * avail))
    core.set_global_option("CUEST_DF_INTEGRAL_DIRECT", bool(need_direct))
    if need_direct:
        gib = float(1024**3)
        core.print_out(
            f"\n   => cuEST DF up-front memory estimate: cached DF needs "
            f"{max_persist / gib:.2f} GiB persistent ({max_peak / gib:.2f} GiB peak) "
            f"vs {avail / gib:.2f} GiB available GPU VRAM; "
            f"selecting CUEST_DF_INTEGRAL_DIRECT=True up-front before SCF <= \n\n"
        )


def run_sapt_dft(name: str, **kwargs) -> core.Wavefunction:
    """Run SAPT(DFT) while restoring all driver-managed options and timers."""
    optstash = p4util.OptionsState(
        ["DF_INTS_IO"],
        ["SCF_TYPE"],
        ["CUEST_DF_INTEGRAL_DIRECT"],
        ["SCF", "REFERENCE"],
        ["SCF", "DFT_GRAC_SHIFT"],
        ["SCF", "SAVE_JK"],
        ["SAPT", "SAPT_DFT_DO_DISP"],
        ["SAPT", "SAPT_DFT_DO_DDFT"],
        ["SAPT", "SAPT_DFT_D3_IE"],
        ["SAPT", "SAPT_DFT_D4_IE"],
        ["SAPT", "SAPT_DFT_D_TYPE"],
    )
    core.timer_on("SAPT(DFT) Energy")
    try:
        return _run_sapt_dft(name, **kwargs)
    finally:
        core.timer_off("SAPT(DFT) Energy")
        optstash.restore()


def _fsapt_coupled_ks_induction() -> bool:
    """Whether F-SAPT solves coupled per-source induction on the SAPT(DFT) KS orbitals."""
    return (core.get_option("FISAPT", "FISAPT_FSAPT_IND_RESPONSE")
            and core.get_option("SAPT", "SAPT_DFT_DO_FSAPT").upper() == "FISAPT"
            and core.get_option("SAPT", "SAPT_DFT_INDUCTION_TYPE").upper() == "CPKS")


def _check_fsapt_coupled_ks_induction(external_potentials) -> None:
    """Reject settings the monomer-Hessian F-SAPT coupled induction does not support yet.

    On KS orbitals only the monomers' own SCF Hessian (``cphf_Hx``: exact-exchange fraction, LRC
    exchange and XC kernel, on GRAC-shifted orbitals when GRAC is on) gives the response the SAPT(DFT)
    induction total is built from, so the sources sum to that total. The HF-like gap + 4J - K - K^T
    product has no such meaning there, so unsupported settings are an error rather than a fallback.
    """
    def opt(module, key):
        return core.get_option(module, key)

    def need(ok, what):
        if not ok:
            raise ValidationError(f"FISAPT_FSAPT_IND_RESPONSE in SAPT(DFT) requires {what}.")

    need(not opt("SAPT", "SAPT_DFT_DO_DDFT") and opt("SCF", "LEVEL_SHIFT") == 0., "no deltaDFT or level shift")
    need(opt("FISAPT", "FISAPT_LINK_ASSIGNMENT") == "C" and not opt("FISAPT", "SSAPT0_SCALE")
         and not opt("FISAPT", "FISAPT_EXCH_PARPERP") and not opt("SAPT", "DO_IND_EXCH_SINF"),
         "FISAPT_LINK_ASSIGNMENT=C and unscaled S^2 exchange-induction")
    options = core.get_global_option_list()
    need(not external_potentials and not any(k in options and opt("SCF", k) for k in ("PCM", "PE", "DDX")),
         "no external potentials or embedding")
    need(not core.get_global_option("USE_CUEST")
         and not ("BRIANQC_ENABLE" in options and core.get_global_option("BRIANQC_ENABLE")), "CPU monomers")


def _run_sapt_dft(name: str, **kwargs) -> core.Wavefunction:
    """Run the SAPT(DFT) interaction energy calculation.

    Top-level driver function for SAPT(DFT). Sets up monomer SCF
    calculations with optional GRAC shifts, builds the SAPT JK cache,
    and calls :func:`sapt_dft` to compute the interaction energy
    components.

    Parameters
    ----------
    name : str
        Name of the SAPT(DFT) method (e.g., ``'sapt(dft)'``).
    **kwargs
        Additional keyword arguments. Recognized keys include ``ref_wfn``
        (reference wavefunction), ``molecule`` (molecular system).

    Returns
    -------
    core.Wavefunction
        The dimer wavefunction with SAPT(DFT) results stored as variables.
    """
    if _fsapt_coupled_ks_induction() and not (
        core.get_global_option("USE_CUEST")
        and core.get_option("SAPT", "SAPT_DFT_FUNCTIONAL").upper() == "HF"
        and core.get_option("SAPT", "SAPT_DFT_DO_DISP")
    ):
        _check_fsapt_coupled_ks_induction(kwargs.get("external_potentials"))
    core.prepare_options_for_module("SAPT")
    cuda_provider_factory = kwargs.pop("cuda_provider_factory", None)
    cuda_dispersion_block_size = kwargs.pop("cuda_dispersion_block_size", 24)
    cuda_dispersion_factor_cache_bytes = kwargs.pop("cuda_dispersion_factor_cache_bytes", 0)
    cuda_memory_limit_bytes = kwargs.pop("cuda_memory_limit_bytes", None)
    if cuda_memory_limit_bytes is not None:
        if isinstance(cuda_memory_limit_bytes, bool) or not isinstance(cuda_memory_limit_bytes, int) or cuda_memory_limit_bytes <= 0:
            raise ValidationError("cuda_memory_limit_bytes must be a positive integer.")
        if cuda_provider_factory is None:
            from .sapt_cuest_integrals import default_cuda_provider_factory

            @contextlib.contextmanager
            def _bounded_factory(primary, auxiliary, _lim=cuda_memory_limit_bytes):
                with default_cuda_provider_factory(primary, auxiliary, memory_limit_bytes=_lim) as prov:
                    yield prov

            cuda_provider_factory = _bounded_factory
    induction_type = core.get_option("SAPT", "SAPT_DFT_INDUCTION_TYPE").upper()
    do_delta_hf = core.get_option("SAPT", "SAPT_DFT_DO_DHF")
    fsapt_type = core.get_option("SAPT", "SAPT_DFT_DO_FSAPT").upper()
    do_fsapt = fsapt_type != "NONE"
    if induction_type == "NONE" and do_fsapt:
        raise ValidationError("F-SAPT requires induction; SAPT_DFT_INDUCTION_TYPE=NONE is unavailable.")
    if induction_type == "CPHF" and fsapt_type == "SAPTDFT":
        raise ValidationError(
            "SAPTDFT F-SAPT requires SAPT(DFT) fragment induction; "
            "use SAPT_DFT_DO_FSAPT=FISAPT with SAPT_DFT_INDUCTION_TYPE=CPHF."
        )

    use_einsums = core.get_option("SAPT", "SAPT_DFT_USE_EINSUMS")

    # Build SAPT cache
    if einsums_available and use_einsums:
        # einsums v2 bootstraps its runtime lazily; there is no initialize().
        jk_terms = sapt_jk_terms_ein
    else:
        # If einsums is not available, need to conditionally stop einsums
        # without adding einsums_available and use_einsums to every check.
        use_einsums = False
        jk_terms = sapt_jk_terms

    # Alter default algorithm
    if not core.has_global_option_changed("SCF_TYPE"):
        core.set_global_option("SCF_TYPE", "DF")

    # Get the molecule of interest
    ref_wfn = kwargs.get("ref_wfn", None)
    if ref_wfn is None:
        sapt_dimer_initial = kwargs.pop("molecule", core.get_active_molecule())
    else:
        core.print_out(
            'Warning! SAPT argument "ref_wfn" is only able to use molecule information.'
        )
        sapt_dimer_initial = ref_wfn.molecule()

    sapt_dimer, monomerA, monomerB = proc_util.prepare_sapt_molecule(
        sapt_dimer_initial, "dimer"
    )

    if getattr(sapt_dimer_initial, "_initial_cartesian", None) is not None:
        sapt_dimer._initial_cartesian = sapt_dimer_initial._initial_cartesian
        monomerA._initial_cartesian = core.Matrix.from_array(
            sapt_dimer._initial_cartesian.np.copy()
        )
        monomerB._initial_cartesian = core.Matrix.from_array(
            sapt_dimer._initial_cartesian.np.copy()
        )

    data = {}
    # Grab overall settings
    do_mon_grac_shift_A = False
    do_mon_grac_shift_B = False
    mon_a_shift = core.get_option("SAPT", "SAPT_DFT_GRAC_SHIFT_A")
    mon_b_shift = core.get_option("SAPT", "SAPT_DFT_GRAC_SHIFT_B")
    # A shift <= -1 is a request to run that monomer without GRAC. Replace it
    # by 0 here, before anything can forward it to DFT_GRAC_SHIFT: a zero
    # shift is never applied to the monomer SCF.
    grac_disabled_A = (
        core.has_option_changed("SAPT", "SAPT_DFT_GRAC_SHIFT_A")
        and mon_a_shift <= GRAC_SHIFT_DISABLED
    )
    grac_disabled_B = (
        core.has_option_changed("SAPT", "SAPT_DFT_GRAC_SHIFT_B")
        and mon_b_shift <= GRAC_SHIFT_DISABLED
    )
    if grac_disabled_A:
        mon_a_shift = 0.0
    if grac_disabled_B:
        mon_b_shift = 0.0
    grac_compute = core.get_option("SAPT", "SAPT_DFT_GRAC_COMPUTE")
    shift_only = core.get_option("SAPT", "SAPT_DFT_GRAC_SHIFT_ONLY")
    grac_use_ext_pot = core.get_option("SAPT", "SAPT_DFT_GRAC_USE_EXT_POT")

    if (
        not core.has_option_changed("SAPT", "SAPT_DFT_GRAC_SHIFT_A")
        and grac_compute.upper() != "NONE"
    ):
        do_mon_grac_shift_A = True
    if (
        not core.has_option_changed("SAPT", "SAPT_DFT_GRAC_SHIFT_B")
        and grac_compute.upper() != "NONE"
    ):
        do_mon_grac_shift_B = True

    sapt_dft_functional = core.get_option("SAPT", "SAPT_DFT_FUNCTIONAL")
    sapt_sup = build_superfunctional(sapt_dft_functional.lower(), True, npoints=1, deriv=1)[0]
    functional_needs_vv10 = sapt_sup.needs_vv10()
    e_disp_param_name = None
    do_vv10 = False
    supported_functionals_edisp = ["hf", "pbe0", "b3lyp"]

    # SAPT_DFT_D4_IE and SAPT_DFT_D3_IE control whether to run -D3/-D4.
    # Explicit user settings are honored for plain SAPT(DFT); method aliases
    # below temporarily override them and the public wrapper restores them.
    # Need to identify which flavor of -D we are using
    if "-D4" in name.upper():
        d4_type = core.get_option("SAPT", "SAPT_DFT_D_TYPE").lower()
        if "-D4(S)" in name.upper():
            core.print_out(r"SAPT(DFT)-D4(S): -D4(S) for dispersion")
            e_disp_param_name = (
                f"sapt({sapt_dft_functional.lower()})(s)"
                if sapt_dft_functional.lower() != "hf"
                else "hf"
            )
            if sapt_dft_functional.lower() not in supported_functionals_edisp:
                raise ValueError(
                    "SAPT(DFT)-D4 with D4(S) parameters is currently only available for PBE0 and B3LYP."
                    f" Functional {sapt_dft_functional.lower()} does not have D4(S) parameters defined."
                )
            core.set_global_option("SAPT_DFT_DO_DISP", 0)
            core.set_global_option("SAPT_DFT_D4_IE", 1)
            core.set_global_option("SAPT_DFT_DO_DDFT", 0)
            core.set_global_option("SAPT_DFT_D_TYPE", "supermolecular")
        elif "-D4(I)" in name.upper():
            core.print_out(r"SAPT(DFT)-D4(I): -D4(I) for dispersion")
            # D4(I) uses intermolecular atom-pair summation together with the
            # SAPT functional's dedicated (I) damping-parameter record.
            e_disp_param_name = (
                f"sapt({sapt_dft_functional.lower()})(i)"
                if sapt_dft_functional.lower() != "hf"
                else "hf"
            )
            if sapt_dft_functional.lower() not in supported_functionals_edisp:
                raise ValueError(
                    "SAPT(DFT)-D4 with D4(I) parameters is currently only available for PBE0 and B3LYP."
                    f" Functional {sapt_dft_functional.lower()} does not have D4(I) parameters defined."
                )
            core.set_global_option("SAPT_DFT_DO_DISP", 0)
            core.set_global_option("SAPT_DFT_D4_IE", 1)
            core.set_global_option("SAPT_DFT_DO_DDFT", 0)
            core.set_global_option("SAPT_DFT_D_TYPE", "intermolecular")
        elif "DFT-D4" in name.upper():
            core.print_out(r"DFT-D4(SAPT): $\Delta$-DFT+D4 for dispersion")
            core.set_global_option("SAPT_DFT_DO_DISP", 0)
            core.set_global_option("SAPT_DFT_D4_IE", 1)
            core.set_global_option("SAPT_DFT_DO_DDFT", 1)
            core.set_global_option("SAPT_DFT_D_TYPE", "gd4_supermolecular")
            e_disp_param_name = (
                sapt_dft_functional.lower()
                if sapt_dft_functional.lower() != "hf"
                else "hf"
            )
        else:
            raise ValueError(
                "SAPT(DFT)-D4 must be specified as 'SAPT(DFT)-D4(S)' or "
                "'SAPT(DFT)-D4(I)' through setting SAPT_DFT_D_TYPE to "
                "'supermolecular' or 'intermolecular'."
            )
    elif "-D3" in name.upper():
        d4_type = core.get_option("SAPT", "SAPT_DFT_D_TYPE").lower()
        if "-D3(S)" in name.upper():
            core.print_out(r"SAPT(DFT)-D3(S): -D3(S) for dispersion")
            e_disp_param_name = (
                f"sapt({sapt_dft_functional.lower()})(s)"
                if sapt_dft_functional.lower() != "hf"
                else "hf"
            )
            if sapt_dft_functional.lower() not in supported_functionals_edisp:
                raise ValueError(
                    "SAPT(DFT)-D3 with D3(S) parameters is currently only available for PBE0 and B3LYP."
                    f" Functional {sapt_dft_functional.lower()} does not have D3(S) parameters defined."
                )
            core.set_global_option("SAPT_DFT_DO_DISP", 0)
            core.set_global_option("SAPT_DFT_D3_IE", 1)
            core.set_global_option("SAPT_DFT_DO_DDFT", 0)
            core.set_global_option("SAPT_DFT_D_TYPE", "supermolecular")
        elif "-D3(I)" in name.upper():
            core.print_out(r"SAPT(DFT)-D3(I): -D3(I) for dispersion")
            e_disp_param_name = (
                f"sapt({sapt_dft_functional.lower()})(i)"
                if sapt_dft_functional.lower() != "hf"
                else "hf"
            )
            if sapt_dft_functional.lower() not in supported_functionals_edisp:
                raise ValueError(
                    "SAPT(DFT)-D3 with D3(I) parameters is currently only available for PBE0 and B3LYP."
                    f" Functional {sapt_dft_functional.lower()} does not have D3(I) parameters defined."
                )
            core.set_global_option("SAPT_DFT_DO_DISP", 0)
            core.set_global_option("SAPT_DFT_D3_IE", 1)
            core.set_global_option("SAPT_DFT_DO_DDFT", 0)
            core.set_global_option("SAPT_DFT_D_TYPE", "intermolecular")
        elif "DFT-D3" in name.upper():
            core.print_out(r"DFT-D3(SAPT): $\Delta$-DFT+D3 for dispersion")
            core.set_global_option("SAPT_DFT_DO_DISP", 0)
            core.set_global_option("SAPT_DFT_D3_IE", 1)
            core.set_global_option("SAPT_DFT_DO_DDFT", 1)
            core.set_global_option("SAPT_DFT_D_TYPE", "gd3_supermolecular")
            e_disp_param_name = (
                sapt_dft_functional.lower()
                if sapt_dft_functional.lower() != "hf"
                else "hf"
            )
        else:
            raise ValueError(
                "SAPT(DFT)-D3 must be specified as 'SAPT(DFT)-D3(S)' or "
                "'SAPT(DFT)-D3(I)' through setting SAPT_DFT_D_TYPE to "
                "'supermolecular' or 'intermolecular'."
            )
        # # Re-prepare options after local option changes
        # core.prepare_options_for_module("SAPT")
    elif "-VV10" in name.upper():
        core.print_out(r"DFT-VV10(SAPT): $\Delta$-DFT+VV10 for dispersion")
        core.set_global_option("SAPT_DFT_DO_DISP", 0)
        core.set_global_option("SAPT_DFT_DO_DDFT", 1)
        do_vv10 = True


    if functional_needs_vv10 and "-VV10" not in name.upper():
        raise ValidationError(
            "SAPT(DFT): functionals with an intrinsic VV10 term (for example, wb97m-v) "
            "are not supported through plain SAPT(DFT) because VV10 conflicts with the "
            "natural FDDS dispersion model. Use DFT-VV10(SAPT) instead."
        )

    do_delta_dft = core.get_option("SAPT", "SAPT_DFT_DO_DDFT")
    do_disp = core.get_option("SAPT", "SAPT_DFT_DO_DISP")
    sapt_dft_D4_IE = core.get_option("SAPT", "SAPT_DFT_D4_IE")
    sapt_dft_D3_IE = core.get_option("SAPT", "SAPT_DFT_D3_IE")
    do_dft = sapt_dft_functional != "HF"
    use_cuda_dispersion = _automatic_cuda_dispersion(
        do_dft, do_disp, fsapt_type, einsums_available and use_einsums,
        cuda_provider_factory, kwargs.get("external_potentials"), cuda_dispersion_block_size,
        factor_cache_bytes=cuda_dispersion_factor_cache_bytes)
    _validate_einsums_dispersion(do_dft, do_disp, fsapt_type, use_einsums)
    if kwargs.get("jk") is None:
        _select_cuest_df_mode_upfront(
            sapt_dimer,
            do_disp=do_disp and not (sapt_dft_D3_IE or sapt_dft_D4_IE),
            do_fsapt=do_fsapt,
            use_cuda_dispersion=use_cuda_dispersion,
            memory_limit_bytes=cuda_memory_limit_bytes,
        )
    if shift_only and grac_compute == "NONE":
        raise ValidationError("SAPT_DFT_GRAC_SHIFT_ONLY=true contradicts SAPT_DFT_GRAC_COMPUTE=NONE.")
    if shift_only and not do_dft:
        raise ValidationError("SAPT_DFT_GRAC_SHIFT_ONLY requires a non-HF SAPT_DFT_FUNCTIONAL.")
    if not do_dft:
        do_mon_grac_shift_A = do_mon_grac_shift_B = False

    if do_fsapt and (sapt_dft_D4_IE or sapt_dft_D3_IE):
        dispersion_type = core.get_option("SAPT", "SAPT_DFT_D_TYPE").lower()
        if do_delta_dft or dispersion_type != "intermolecular":
            core.print_out(
                "\n    Warning: the empirical F-SAPT dispersion breakdown uses the "
                "intermolecular atom-pair contributions from the dimer calculation. "
                "For supermolecular and delta-DFT D3/D4 methods, this qualitative "
                "breakdown does not in general sum to the scalar dispersion or total "
                "interaction energy; the reported scalar energies remain authoritative.\n\n"
            )

    # CPHF needs the HF segment for the SAPT0 induction terms, even without delta HF.
    run_hf_segment = do_delta_hf or (induction_type == "CPHF" and do_dft)
    hf_segment_label = "delta HF" if do_delta_hf else "SAPT0 induction"

    # Because SAPT(DFT) FDDS Dispersion doesn't have FSAPT support currently,
    # catch this case when FISAPT is requested with SAPT_DFT_DO_DISP false
    if do_fsapt and do_disp and sapt_dft_functional != "HF":
        raise ValidationError(
            "FSAPT(DFT) currently only supported with empirical dispersion methods "
            "(like SAPT(DFT)-D4(I)) or with SAPT_DFT_FUNCTIONAL=HF."
        )

    raw_external_potentials = kwargs.pop("external_potentials", None)
    do_ext_potential = raw_external_potentials is not None
    external_potentials = (
        validate_external_potential(raw_external_potentials)
        if do_ext_potential
        else {}
    )
    if do_ext_potential:
        kwargs["external_potentials"] = {}
    if grac_use_ext_pot and external_potentials.get("C"):
        core.print_out(
            "\n   Warning: SAPT_DFT_GRAC_USE_EXT_POT excludes C from GRAC shifts. "
            "Place charges belonging in the shift in A/B; the consuming monomer DFT still includes C.\n"
        )


    if (
        do_dft
        and (
            (not core.has_option_changed("SAPT", "SAPT_DFT_GRAC_SHIFT_A"))
            or (not core.has_option_changed("SAPT", "SAPT_DFT_GRAC_SHIFT_B"))
        )
        and grac_compute == "NONE"
    ):
        raise ValidationError(
            'SAPT(DFT): User must set both "SAPT_DFT_GRAC_SHIFT_A" and "_B".  Or, to automatically compute the GRAC shift, set SAPT_DFT_GRAC_COMPUTE to "ITERATIVE" or "SINGLE".'
        )

    if core.get_option("SCF", "REFERENCE") != "RHF":
        raise ValidationError(
            "SAPT(DFT) currently only supports restricted references."
        )


    if do_mon_grac_shift_A or do_mon_grac_shift_B:
        grac_dimer = sapt_dimer
        if grac_use_ext_pot and getattr(sapt_dimer, "_initial_cartesian", None) is not None:
            # Embedding coordinates are in the original input frame, just as
            # in scf_helper. Do not derive a shift in a reoriented QM frame.
            grac_dimer = sapt_dimer.clone()
            grac_dimer.set_geometry(sapt_dimer._initial_cartesian)
            grac_dimer.fix_com(True)
            grac_dimer.fix_orientation(True)
            grac_dimer.update_geometry()
        monomerA_mon_only_bf = grac_dimer.extract_subsets(1)
        monomerB_mon_only_bf = grac_dimer.extract_subsets(2)

    # Print out the title and some information
    core.print_out("\n")
    core.print_out(
        "         ---------------------------------------------------------\n"
    )
    core.print_out("         " + "SAPT(DFT) Procedure".center(58) + "\n")
    core.print_out("\n")
    core.print_out(
        "         " + "by Daniel G. A. Smith, Yi Xie, and Austin M. Wallace".center(58) + "\n"
    )
    core.print_out(
        "         ---------------------------------------------------------\n"
    )
    core.print_out("\n")

    core.print_out(
        "Warning! The default value of SAPT_DFT_EXCH_DISP_SCALE_SCHEME has changed from DISP to FIXED. Please be careful comparing results with earlier versions. \n\n"
    )

    core.print_out("  ==> Algorithm <==\n\n")
    core.print_out("   SAPT DFT Functional     %12s\n" % str(sapt_dft_functional))
    # fmt: off
    core.print_out("   Delta HF                %12s\n" % ("True" if do_delta_hf else "False"))
    core.print_out("   Induction Type          %12s\n" % induction_type)
    core.print_out("   JK Algorithm            %12s\n" % core.get_global_option("SCF_TYPE"))
    # fmt: on
    core.print_out("\n")
    core.print_out("   Required computations:\n")
    if run_hf_segment and not shift_only:
        core.print_out("     HF   (Dimer)\n")
        core.print_out("     HF   (Monomer A)\n")
        core.print_out("     HF   (Monomer B)\n")
    if do_dft and not shift_only:
        core.print_out("     DFT  (Monomer A)\n")
        core.print_out("     DFT  (Monomer B)\n")
    if do_mon_grac_shift_A:
        core.print_out("     GRAC (Monomer A)\n")
    if do_mon_grac_shift_B:
        core.print_out("     GRAC (Monomer B)\n")
    if do_delta_dft and not shift_only:
        core.print_out("     Delta DFT Correction:\n")
        core.print_out("       DFT (Dimer)\n")
        core.print_out("       DFT (Monomer A: No Asymptotic Correction)\n")
        core.print_out("       DFT (Monomer B: No Asymptotic Correction)\n")

    core.print_out("\n")
    core.print_out("   Beginning setup computations\n")

    if do_mon_grac_shift_A:
        core.print_out("     GRAC (Monomer A)\n")
        mon_a_shift = compute_GRAC_shift(
            monomerA_mon_only_bf,
            grac_compute,
            "A",
            results=data,
            external_potentials=external_potentials.get("A") if grac_use_ext_pot else None,
        )
    if do_mon_grac_shift_B:
        core.print_out("     GRAC (Monomer B)\n")
        mon_b_shift = compute_GRAC_shift(
            monomerB_mon_only_bf,
            grac_compute,
            "B",
            results=data,
            external_potentials=external_potentials.get("B") if grac_use_ext_pot else None,
        )

    core.set_variable("SAPT DFT GRAC SHIFT A", mon_a_shift)  # P::e SAPT
    core.set_variable("SAPT DFT GRAC SHIFT B", mon_b_shift)  # P::e SAPT
    data["SAPT DFT GRAC SHIFT A"] = mon_a_shift
    data["SAPT DFT GRAC SHIFT B"] = mon_b_shift
    core.print_out("\n  ==> SAPT(DFT) GRAC Shifts <==\n\n")
    core.print_out("   Monomer   E(monomer) [Eh]   E(ionized) [Eh]     HOMO [Eh]     IP [Eh]   GRAC shift [Eh]\n")
    for label, shift, computed, disabled in (
        ("A", mon_a_shift, do_mon_grac_shift_A, grac_disabled_A),
        ("B", mon_b_shift, do_mon_grac_shift_B, grac_disabled_B),
    ):
        if computed:
            values = [data[f"SAPT DFT GRAC {quantity} {label}"] for quantity in
                      ("MONOMER ENERGY", "IONIZED MONOMER ENERGY", "HOMO", "IP")]
            core.print_out(f"         {label} {values[0]:18.8f} {values[1]:18.8f} {values[2]:13.8f} {values[3]:11.8f} {shift:17.8f}\n")
        else:
            core.print_out(f"         {label} {'':63s} {shift:17.8f}\n")
            if disabled and do_dft:
                core.print_out(
                    f"   Monomer {label} GRAC disabled by SAPT_DFT_GRAC_SHIFT_{label} <= {GRAC_SHIFT_DISABLED:.0f};"
                    " its DFT runs without an asymptotic correction.\n"
                )
            elif do_dft:
                core.print_out(f"   Monomer {label} GRAC shift supplied by the user (not computed).\n")
            else:
                core.print_out(f"   Monomer {label} GRAC shift not applicable for HF.\n")
    core.print_out("   Monomer A GRAC Shift    %12.6f\n" % mon_a_shift)
    core.print_out("   Monomer B GRAC Shift    %12.6f\n" % mon_b_shift)
    data["SAPT DFT GRAC SHIFT ONLY"] = float(shift_only)  # P::e SAPT
    core.set_variable("SAPT DFT GRAC SHIFT ONLY", float(shift_only))  # P::e SAPT
    if shift_only:
        wfn = core.Wavefunction.build(sapt_dimer, core.get_global_option("BASIS"))
        for key, value in data.items():
            wfn.set_variable(key, value)
        core.set_variable("CURRENT ENERGY", 0.0)
        wfn.set_variable("CURRENT ENERGY", 0.0)
        core.print_out("\n   SAPT(DFT) stopped early by request: GRAC shifts only; no interaction energy computed.\n")
        return wfn
    core.print_out("\n")
    # Save integrals
    # We want to try to re-use itegrals for the dimer and monomer SCF's. If we
    # are using Disk based DF (DISK_DF) then we can use the DF_INTS_IO option.
    # MemDF does not know about this option but setting it will be harmless
    # there.
    core.set_global_option("DF_INTS_IO", "SAVE")

    # Compute dimer wavefunction
    hf_wfn_dimer = None
    fsapt_induction_data = None

    # Need to collect external potentials (if exist) to properly set on each
    # SCF correctly. To use scf_helper for SAPT external potentials, we have to
    # manually set external potentials to kwargs["external_potentials"]["C"],
    # before each scf_helper call. This is done with
    # construct_external_potential_in_field_C to combine potentials. This
    # happens for both delta_HF and DFT scf's.
    ext_pot_C = external_potentials.get("C")
    if isinstance(ext_pot_C, np.ndarray):
        ext_pot_C = [np.array(x) for x in ext_pot_C]
    ext_pot_A = external_potentials.get("A")
    ext_pot_B = external_potentials.get("B")
    # A charge may be copied into A/B to reach a GRAC shift while it also sits
    # in C. Trim those copies once, here, so every union below stays additive
    # and the dimer field remains the sum of the two monomer fields.
    ext_pot_A_not_in_C = drop_rows_carried_by(ext_pot_A, ext_pot_C)
    ext_pot_B_not_in_C = drop_rows_carried_by(ext_pot_B, ext_pot_C)
    if run_hf_segment:
        core.set_global_option("DF_INTS_IO", "SAVE")
        core.timer_on("SAPT(DFT):Dimer SCF")
        hf_data = {}

        core.set_local_option("SCF", "SAVE_JK", True)
        if do_ext_potential:
            kwargs["external_potentials"]["C"] = (
                construct_external_potential_in_field_C(
                    [ext_pot_C, ext_pot_A_not_in_C, ext_pot_B_not_in_C]
                )
            )
        hf_wfn_dimer = scf_helper(
            "SCF", molecule=sapt_dimer, banner=f"SAPT(DFT): {hf_segment_label} Dimer", **kwargs
        )
        if do_ext_potential:
            kwargs.pop("external_potentials")
        hf_data["HF DIMER"] = core.variable("CURRENT ENERGY")
        core.timer_off("SAPT(DFT):Dimer SCF")

        core.timer_on("SAPT(DFT):Monomer A SCF")

        jk_obj = hf_wfn_dimer.jk()
        if do_ext_potential and (ext_pot_A is not None or ext_pot_C is not None):
            kwargs["external_potentials"] = {}
            kwargs["external_potentials"]["C"] = (
                construct_external_potential_in_field_C([ext_pot_C, ext_pot_A_not_in_C])
            )
        hf_wfn_A = scf_helper(
            "SCF",
            molecule=monomerA,
            banner=f"SAPT(DFT): {hf_segment_label} Monomer A",
            jk=jk_obj,
            **kwargs,
        )
        if do_ext_potential and kwargs.get("external_potentials"):
            kwargs.pop("external_potentials")
        hf_data["HF MONOMER A"] = core.variable("CURRENT ENERGY")
        core.timer_off("SAPT(DFT):Monomer A SCF")

        core.timer_on("SAPT(DFT):Monomer B SCF")
        # core.IO.change_file_namespace(97, "monomerA", "monomerB")

        if do_ext_potential and (ext_pot_B is not None or ext_pot_C is not None):
            kwargs["external_potentials"] = {}
            kwargs["external_potentials"]["C"] = (
                construct_external_potential_in_field_C([ext_pot_C, ext_pot_B_not_in_C])
            )
        hf_wfn_B = scf_helper(
            "SCF",
            molecule=monomerB,
            banner=f"SAPT(DFT): {hf_segment_label} Monomer B",
            jk=jk_obj,
            **kwargs,
        )
        hf_data["HF MONOMER B"] = core.variable("CURRENT ENERGY")
        core.set_global_option("SAVE_JK", False)
        core.timer_off("SAPT(DFT):Monomer B SCF")

        # After HF scf_helper calls, reconstruct original external_potential
        # dictionary.
        if do_ext_potential:
            kwargs["external_potentials"] = {}
        if ext_pot_C is not None:
            kwargs["external_potentials"]["C"] = ext_pot_C
        if ext_pot_A is not None:
            kwargs["external_potentials"]["A"] = ext_pot_A
        if ext_pot_B is not None:
            kwargs["external_potentials"]["B"] = ext_pot_B

        if do_dft:  # For SAPT(HF) do the JK terms in sapt_dft()
            # Grab JK object and set to A (so we do not save many JK objects)
            sapt_jk = hf_wfn_B.jk()
            hf_wfn_A.set_jk(sapt_jk)
            core.set_global_option("SAVE_JK", False)

            # Move it back to monomer A
            # core.IO.change_file_namespace(97, "monomerB", "dimer")

            core.print_out("\n")
            core.print_out(
                "         ---------------------------------------------------------\n"
            )
            segment_name = f"SAPT(DFT): {hf_segment_label} Segment"
            core.print_out("         " + segment_name.center(58) + "\n")
            core.print_out("\n")
            core.print_out(
                "         " + "by Daniel G. A. Smith and Rob Parrish".center(58) + "\n"
            )
            core.print_out(
                "         ---------------------------------------------------------\n"
            )
            core.print_out("\n")

            # Need to properly set external potentials for SAPT0 terms
            if do_ext_potential:
                kwargs["external_potentials"] = {}
                hf_wfn_dimer.del_potential_variable("C")
                _set_external_potentials_to_wavefunction(
                    construct_external_potential_in_field_C([ext_pot_A, ext_pot_B]),
                    hf_wfn_dimer,
                )
                if ext_pot_C is not None:
                    kwargs["external_potentials"]["C"] = ext_pot_C
                if ext_pot_A is not None:
                    kwargs["external_potentials"]["A"] = ext_pot_A
                    _set_external_potentials_to_wavefunction(ext_pot_A, hf_wfn_A)
                if ext_pot_B is not None:
                    kwargs["external_potentials"]["B"] = ext_pot_B
                    _set_external_potentials_to_wavefunction(ext_pot_B, hf_wfn_B)

            # Build the SAPT0 cache needed for electrostatics and exchange.
            hf_cache = jk_terms.build_sapt_jk_cache(
                hf_wfn_dimer,
                hf_wfn_A,
                hf_wfn_B,
                sapt_jk,
                True,
                external_potentials=kwargs.get("external_potentials", None),
            )

            # Electrostatics
            core.timer_on("SAPT(HF):elst")
            elst, extern_extern_IE = jk_terms.electrostatics(hf_cache, True)
            hf_data["extern_extern_IE"] = extern_extern_IE
            hf_data.update(elst)
            core.timer_off("SAPT(HF):elst")

            # Exchange
            core.timer_on("SAPT(HF):exch")
            exch = jk_terms.exchange(hf_cache, sapt_jk, True)
            hf_data.update(exch)
            core.timer_off("SAPT(HF):exch")

            if induction_type != "NONE":
                core.timer_on("SAPT(HF):ind")
                ind = jk_terms.induction(
                    hf_cache,
                    sapt_jk,
                    True,
                    maxiter=core.get_option("SAPT", "MAXITER"),
                    conv=core.get_option("SAPT", "CPHF_R_CONVERGENCE"),
                    Sinf=core.get_option("SAPT", "DO_IND_EXCH_SINF"),
                )
                hf_data.update(ind)
                core.timer_off("SAPT(HF):ind")

            dhf_value = (
                hf_data["HF DIMER"] - hf_data["HF MONOMER A"] - hf_data["HF MONOMER B"]
            )
            if do_delta_hf:
                data["DHF VALUE"] = dhf_value
            # The DFT segment reuses these term names, so keep the HF values.
            data.update(sapt_hf_segment_variables(hf_data))

            core.print_out("\n")
            if induction_type == "NONE":
                if do_delta_hf:
                    data["Delta HF Correction"] = (
                        dhf_value - hf_data["Elst10,r"] - hf_data["Exch10"]
                    )
                core.print_out("   SAPT0 induction skipped; induction will be assigned from delta HF.\n")
            elif do_delta_hf:
                core.print_out(
                    print_sapt_hf_summary(
                        hf_data,
                        "SAPT(HF)",
                        dimer_wfn=hf_wfn_dimer,
                        delta_hf=dhf_value,
                    )
                )
                data["Delta HF Correction"] = core.variable("SAPT(DFT) Delta HF")
            else:
                core.print_out(print_sapt_hf_induction_summary(hf_data, "SAPT(HF)"))
            if induction_type == "CPHF":
                data.update(ind)
                if do_delta_hf:
                    hf_data["Delta HF Correction"] = data["Delta HF Correction"]
                if fsapt_type == "FISAPT":
                    # Keep the J_P matrices independent of the HF JK object,
                    # which is finalized below, so the later FISAPT::find()
                    # cannot dereference released storage.
                    hf_cache["J_P_A"] = hf_cache["J_P_A"].clone()
                    hf_cache["J_P_B"] = hf_cache["J_P_B"].clone()

                    # Retain the SAPT0 cache and wavefunctions so FISAPT::find()
                    # can partition the same HF induction used by CPHF.
                    fsapt_induction_data = (
                        hf_wfn_A,
                        hf_wfn_B,
                        hf_cache,
                        hf_data.copy(),
                    )
            sapt_jk.finalize()

            del hf_cache
            del hf_wfn_A, hf_wfn_B, sapt_jk
            core.release_freed_memory()

        else:
            wfn_A = hf_wfn_A
            wfn_B = hf_wfn_B
            data["DFT MONOMER A"] = hf_data["HF MONOMER A"]
            data["DFT MONOMER B"] = hf_data["HF MONOMER B"]
            dhf_value = (
                hf_data["HF DIMER"] - hf_data["HF MONOMER A"] - hf_data["HF MONOMER B"]
            )
            data["DHF VALUE"] = dhf_value

    if hf_wfn_dimer is None and not do_fsapt:
        dimer_wfn = core.Wavefunction.build(sapt_dimer, core.get_global_option("BASIS"))
    # If we did not compute HF wavefunction, we still need orbital coefficients
    # for IBOLocalizer2
    elif hf_wfn_dimer is None and do_fsapt:
        dimer_wfn = scf_helper(
            "SCF",
            molecule=sapt_dimer,
            banner="SAPT(DFT): Dimer for Localization",
            **kwargs,
        )
    else:
        dimer_wfn = hf_wfn_dimer

    if do_dft or not do_delta_hf:
        # Set the primary functional
        core.set_local_option("SCF", "REFERENCE", "RKS")

        # Compute Monomer A wavefunction
        core.timer_on("SAPT(DFT): Monomer A DFT")
        if mon_a_shift:
            core.set_global_option("DFT_GRAC_SHIFT", mon_a_shift)

        core.set_global_option("SAVE_JK", True)
        if do_ext_potential and (ext_pot_A is not None or ext_pot_C is not None):
            kwargs["external_potentials"] = {}
            kwargs["external_potentials"]["C"] = (
                construct_external_potential_in_field_C([ext_pot_C, ext_pot_A_not_in_C])
            )
        elif do_ext_potential:
            kwargs["external_potentials"] = {}

        wfn_A = scf_helper(
            sapt_dft_functional,
            post_scf=False,
            molecule=monomerA,
            banner="SAPT(DFT): DFT Monomer A",
            **kwargs,
        )
        if do_ext_potential and kwargs.get("external_potentials"):
            kwargs.pop("external_potentials")
        data["DFT MONOMERA"] = core.variable("CURRENT ENERGY")

        core.set_global_option("DFT_GRAC_SHIFT", 0.0)
        core.timer_off("SAPT(DFT): Monomer A DFT")

        # Compute Monomer B wavefunction
        core.timer_on("SAPT(DFT): Monomer B DFT")

        if mon_b_shift:
            core.set_global_option("DFT_GRAC_SHIFT", mon_b_shift)

        core.set_global_option("SAVE_JK", True)
        if do_ext_potential and (ext_pot_B is not None or ext_pot_C is not None):
            kwargs["external_potentials"] = {}
            kwargs["external_potentials"]["C"] = (
                construct_external_potential_in_field_C([ext_pot_C, ext_pot_B_not_in_C])
            )
        wfn_B = scf_helper(
            sapt_dft_functional,
            post_scf=False,
            molecule=monomerB,
            banner="SAPT(DFT): DFT Monomer B",
            jk=wfn_A.jk(),
            **kwargs,
        )
        data["DFT MONOMERB"] = core.variable("CURRENT ENERGY")
        core.timer_off("SAPT(DFT): Monomer B DFT")
        if do_ext_potential:
            kwargs["external_potentials"] = {}
        if ext_pot_C is not None:
            kwargs["external_potentials"]["C"] = ext_pot_C
        if ext_pot_A is not None:
            kwargs["external_potentials"]["A"] = ext_pot_A
        if ext_pot_B is not None:
            kwargs["external_potentials"]["B"] = ext_pot_B
    # Reset external potentials on kwargs['external_potentials']
    kwargs["external_potentials"] = {}
    if do_ext_potential:
        dimer_wfn.del_potential_variable("C")
        _set_external_potentials_to_wavefunction(
            construct_external_potential_in_field_C([ext_pot_A, ext_pot_B]),
            dimer_wfn,
        )
        if ext_pot_C is not None:
            kwargs["external_potentials"]["C"] = ext_pot_C
        if ext_pot_A is not None:
            kwargs["external_potentials"]["A"] = ext_pot_A
            _set_external_potentials_to_wavefunction(ext_pot_A, wfn_A)
        if ext_pot_B is not None:
            kwargs["external_potentials"]["B"] = ext_pot_B
            _set_external_potentials_to_wavefunction(ext_pot_B, wfn_B)

    # Save JK object
    sapt_jk = wfn_B.jk()
    wfn_A.set_jk(sapt_jk)

    # Bound unconditionally: the VV10 branch below checks it even when the
    # delta-DFT segment is skipped.
    dft_wfn_dimer = None
    if do_delta_dft and do_dft:
        optstash2 = p4util.OptionsState(
            ["SCF_TYPE"],
            ["SCF", "REFERENCE"],
            ["SCF", "DFT_GRAC_SHIFT"],
            ["SCF", "SAVE_JK"],
        )
        core.set_local_option("SCF", "DFT_GRAC_SHIFT", 0.0)
        # Enable SAVE_JK so JK objects can be reused across calculations
        core.set_local_option("SCF", "SAVE_JK", True)
        core.print_out("\n")
        core.print_out(
            "         ---------------------------------------------------------\n"
        )
        core.print_out("         " + "SAPT(DFT): delta DFT Segment".center(58) + "\n")
        core.print_out("\n")
        core.timer_on("SAPT(DFT):delta DFT")

        monomer_A_molecule = monomerA
        monomer_B_molecule = monomerB

        core.timer_on("SAPT(DFT):Dimer DFT")
        dimer_dft_kwargs = {}
        monomer_a_dft_kwargs = {}
        monomer_b_dft_kwargs = {}
        if do_ext_potential:
            dimer_dft_kwargs["external_potentials"] = {
                "C": construct_external_potential_in_field_C(
                    [ext_pot_C, ext_pot_A_not_in_C, ext_pot_B_not_in_C]
                )
            }
            monomer_a_dft_kwargs["external_potentials"] = {
                "C": construct_external_potential_in_field_C([ext_pot_C, ext_pot_A_not_in_C])
            }
            monomer_b_dft_kwargs["external_potentials"] = {
                "C": construct_external_potential_in_field_C([ext_pot_C, ext_pot_B_not_in_C])
            }

        dft_wfn_dimer = run_scf(
            sapt_dft_functional.lower(),
            molecule=sapt_dimer,
            jk=sapt_jk,
            **dimer_dft_kwargs,
        )
        data["DFT DIMER ENERGY"] = core.variable("CURRENT ENERGY")
        core.timer_off("SAPT(DFT):Dimer DFT")

        core.timer_on("SAPT(DFT):Monomer A DFT")
        run_scf(
            sapt_dft_functional.lower(),
            molecule=monomer_A_molecule,
            jk=sapt_jk,
            **monomer_a_dft_kwargs,
        )
        data["DFT MONOMER A ENERGY"] = core.variable("CURRENT ENERGY")
        core.timer_off("SAPT(DFT):Monomer A DFT")

        core.timer_on("SAPT(DFT):Monomer B DFT")
        run_scf(
            sapt_dft_functional.lower(),
            molecule=monomer_B_molecule,
            jk=sapt_jk,
            **monomer_b_dft_kwargs,
        )
        data["DFT MONOMER B ENERGY"] = core.variable("CURRENT ENERGY")
        core.timer_off("SAPT(DFT):Monomer B DFT")

        core.timer_off("SAPT(DFT):delta DFT")
        core.print_out("\n")
        data["DFT IE"] = (
            data["DFT DIMER ENERGY"]
            - data["DFT MONOMER A ENERGY"]
            - data["DFT MONOMER B ENERGY"]
        )
        optstash2.restore()
    elif do_delta_dft and not do_dft:
        raise ValueError(
            "SAPT(DFT): delta DFT correction requested when running HF. Set SAPT_DFT_DO_DDFT to False or use a DFT functional."
        )

    # If a -D dispersion requested above, we now compute those values
    if sapt_dft_D4_IE:
        core.print_out("\n")
        core.print_out(
            "         ---------------------------------------------------------\n"
        )
        core.print_out(
            "         " + "SAPT(DFT): D4 Interaction Energy".center(58) + "\n"
        )
        core.print_out("\n")
        core.timer_on("SAPT(DFT):D4 Interaction Energy")
        d4_type = core.get_option("SAPT", "SAPT_DFT_D_TYPE").lower()

        edisp_interaction_energy.sapt_dft_d4_interaction_energy(
            sapt_dimer=sapt_dimer,
            monomerA=monomerA,
            monomerB=monomerB,
            dimer_wfn=dimer_wfn,
            dftd4_functional_name=e_disp_param_name,
            d4_type=d4_type,
            data=data,
        )
        core.timer_off("SAPT(DFT):D4 Interaction Energy")
    elif sapt_dft_D3_IE:
        core.print_out("\n")
        core.print_out(
            "         ---------------------------------------------------------\n"
        )
        core.print_out(
            "         " + "SAPT(DFT): D3 Interaction Energy".center(58) + "\n"
        )
        core.print_out("\n")
        core.timer_on("SAPT(DFT):D3 Interaction Energy")
        d3_type = core.get_option("SAPT", "SAPT_DFT_D_TYPE").lower()

        edisp_interaction_energy.sapt_dft_d3_interaction_energy(
            sapt_dimer=sapt_dimer,
            monomerA=monomerA,
            monomerB=monomerB,
            dimer_wfn=dimer_wfn,
            dftd3_functional_name=e_disp_param_name,
            d3_type=d3_type,
            data=data,
        )
        core.timer_off("SAPT(DFT):D3 Interaction Energy")
    elif do_vv10:
        core.print_out("\n")
        core.print_out(
            "         ---------------------------------------------------------\n"
        )
        core.print_out(
            "         " + "SAPT(DFT): VV10 Interaction Energy".center(58) + "\n"
        )
        core.print_out("\n")
        core.timer_on("SAPT(DFT):VV10 Interaction Energy")
        if dft_wfn_dimer is None:
            raise ValidationError(
                "SAPT(DFT): DFT-VV10(SAPT) requires delta-DFT wavefunctions "
                "(set SAPT_DFT_DO_DDFT=True or use DFT-VV10(SAPT) method name)."
            )

        # VV10 is a nonlocal density functional; its energy changes when the
        # basis is extended with ghost atoms.  Using bare monomer wavefunctions
        # (monomer basis) against a dimer wavefunction (full dimer basis) would
        # produce large BSSE artefacts.  Instead, run CP-corrected monomer SCFs
        # in the full dimer basis so the supermolecular subtraction is
        # internally consistent.
        core.print_out(
            "         VV10: running CP-corrected monomer SCFs in dimer basis\n\n"
        )
        # The monomer B GRAC shift is still set globally here, and the dimer
        # SCF ran unshifted; the CP monomers must match the dimer.
        core.set_global_option("DFT_GRAC_SHIFT", 0.0)
        core.timer_on("SAPT(DFT):VV10 Monomer A CP")
        monomerA_cp = sapt_dimer.extract_subsets(1, 2)
        dft_wfn_monomerA_cp = run_scf(
            sapt_dft_functional.lower(), molecule=monomerA_cp, jk=sapt_jk
        )
        core.timer_off("SAPT(DFT):VV10 Monomer A CP")

        core.timer_on("SAPT(DFT):VV10 Monomer B CP")
        monomerB_cp = sapt_dimer.extract_subsets(2, 1)
        dft_wfn_monomerB_cp = run_scf(
            sapt_dft_functional.lower(), molecule=monomerB_cp, jk=sapt_jk
        )
        core.timer_off("SAPT(DFT):VV10 Monomer B CP")

        edisp_interaction_energy.sapt_dft_vv10_interaction_energy(
            dimer_wfn=dft_wfn_dimer,
            monomerA_wfn=dft_wfn_monomerA_cp,
            monomerB_wfn=dft_wfn_monomerB_cp,
            data=data,
        )
        core.timer_off("SAPT(DFT):VV10 Interaction Energy")

    core.set_global_option("SAVE_JK", False)
    core.set_global_option("DFT_GRAC_SHIFT", 0.0)

    # Write out header
    scf_alg = core.get_global_option("SCF_TYPE")
    sapt_dft_header(
        sapt_dft_functional, mon_a_shift, mon_b_shift, bool(do_delta_hf), scf_alg
    )

    # Call SAPT(DFT)
    sapt_jk = wfn_B.jk()
    sapt_dft(
        dimer_wfn,
        wfn_A,
        wfn_B,
        do_dft=do_dft,
        sapt_jk=sapt_jk,
        data=data,
        print_header=False,
        delta_hf=do_delta_hf,
        cleanup_jk=True,
        external_potentials=kwargs.get("external_potentials", None),
        do_delta_dft=do_delta_dft,
        do_disp=do_disp,
        fsapt_induction_data=fsapt_induction_data,
        cuda_provider_factory=cuda_provider_factory,
        cuda_dispersion_block_size=cuda_dispersion_block_size,
        cuda_dispersion_factor_cache_bytes=cuda_dispersion_factor_cache_bytes,
    )

    # Copy data back into globals
    for k, v in data.items():
        core.set_variable(k, v)
        dimer_wfn.set_variable(k, v)

    return dimer_wfn


def drop_rows_carried_by(potential, reference):
    """Drop point/diffuse rows of *potential* that *reference* already carries.

    Used to copy a charge into A/B (so it enters that monomer's GRAC shift)
    while it also sits in the environment field C, without charging the
    consuming monomer twice. Only rows that are exactly equal to a reference
    row are removed, and only against C: rows shared between A and B must be
    left alone, since A and B partition the field the dimer sees.

    Matrix operators are opaque and pass through untouched.
    """
    if not potential or not reference:
        return potential
    trimmed = {}
    for mode, values in potential.items():
        if mode == "matrix":
            trimmed[mode] = values
            continue
        carried = {tuple(row) for row in reference.get(mode, [])}
        trimmed[mode] = [row for row in values if tuple(row) not in carried]
    return trimmed


def construct_external_potential_in_field_C(potentials):
    """Concatenate point/diffuse rows; sum opaque matrix operators.

    Rows are never dropped here. The field the dimer sees has to equal the
    sum of the fields the monomers see or the embedding contribution fails
    to cancel in the SAPT decomposition, and two equal rows mean two equal
    charges. Use :py:func:`drop_rows_carried_by` to remove a monomer's rows
    that C already carries before combining.
    """
    combined = {}
    for potential in potentials:
        if not potential:
            continue
        for mode, values in potential.items():
            if mode == "matrix":
                matrix = np.asarray(values)
                if mode in combined:
                    if np.asarray(combined[mode]).shape != matrix.shape:
                        raise ValidationError(
                            "SAPT(DFT): external-potential matrices must have identical dimensions before combination."
                        )
                    combined[mode] = (np.asarray(combined[mode]) + matrix).tolist()
                else:
                    combined[mode] = matrix.tolist()
            else:
                combined.setdefault(mode, []).extend(values)
    return combined


sapt_dft_grac_convergence_tier_options = {
    "SINGLE": [
        {
            "SCF_INITIAL_ACCELERATOR": "ADIIS",
        }
    ],
    "ITERATIVE": [
        {
            "SCF_INITIAL_ACCELERATOR": "ADIIS",
        },
        {
            "LEVEL_SHIFT": 0.1,
            "LEVEL_SHIFT_CUTOFF": 1e-05,
            "SCF_INITIAL_ACCELERATOR": "ADIIS",
            "MAXITER": 200,
        },
        {
            "LEVEL_SHIFT": 0.5,
            "LEVEL_SHIFT_CUTOFF": 1e-3,
            "SCF_INITIAL_ACCELERATOR": "ADIIS",
            "MAXITER": 200,
        },
        {
            "LEVEL_SHIFT": 0.01,
            "LEVEL_SHIFT_CUTOFF": 1e-2,
            "SCF_INITIAL_ACCELERATOR": "ADIIS",
            "MAXITER": 200,
        },
    ],
}


@contextlib.contextmanager
def _without_lr_exchange_kernel(wfns, active):
    """Zero x_beta on the LRC monomer functionals for the duration of the block.

    RHF::twoel_Hx_full adds -x_beta wK to the CPKS Hessian product; x_beta enters nothing
    else there (the xc kernel comes from the functional's own components and the GRAC
    potential is fixed at initialization), so this removes exactly the long-range
    exact-exchange term from the coupled induction kernel. Restored on exit, also on error.
    """
    saved = [(wfn.functional(), wfn.functional().x_beta()) for wfn in wfns if wfn.functional().is_x_lrc()]
    if not active or not saved:
        yield
        return
    core.print_out("\n   Coupled induction kernel: long-range exact exchange (x_beta wK) omitted"
                   " (SAPT_DFT_IND_LR_EXCH_KERNEL false)\n")
    try:
        for func, _ in saved:
            func.set_lock(False)
            func.set_x_beta(0.0)
            func.set_lock(True)
        yield
    finally:
        for func, beta in saved:
            func.set_lock(False)
            func.set_x_beta(beta)
            func.set_lock(True)


def _grac_cation_ground_state(dft_functional, mol_cation, jk_obj, wfn_given, scf_kwargs):
    """Converge the GRAC cation from the neutral orbitals (GUESS READ) and from SAD, and keep the
    lower energy. Either guess alone can land on an excited cation state: from SAD, wB97X ethene
    converges to its second ionization (13.0 eV, against 10.4 eV from the neutral orbitals) and
    n-pentane sits 0.2-0.35 eV high; from the neutral orbitals, wB97X pyridine lands 0.05 eV above
    the SAD state, its n/pi cation states being nearly degenerate.
    """
    nelec_cation = wfn_given.nalpha() + wfn_given.nbeta() - 1
    best = None
    read_file = core.Wavefunction.build(mol_cation, core.get_global_option("BASIS")).get_scratch_filename(180)
    for guess in ("READ", "SAD"):
        core.set_local_option("SCF", "GUESS", guess)
        if guess == "READ":
            wfn_given.to_file(read_file)
        try:
            wfn = run_scf(dft_functional.lower(), molecule=mol_cation, jk=jk_obj, **scf_kwargs)
        except ConvergenceError:
            core.print_out(f"  GRAC cation from the {guess} guess did not converge.\n")
            continue
        except ValidationError as err:
            # e.g. BASIS_GUESS cannot be combined with GUESS READ
            core.print_out(f"  GRAC cation: {guess} guess unavailable ({err}).\n")
            continue
        finally:
            if guess == "READ" and os.path.isfile(read_file + ".npy"):
                os.remove(read_file + ".npy")
        energy = wfn.energy()
        # A same-reference READ (open-shell neutral, UKS -> UKS) keeps the guess's electron count, and would
        # converge back to the neutral; refuse anything that is not one electron short. No energy test: an
        # anion unbound in a small basis (OH-/STO-3G) legitimately sits above its detached neutral.
        if wfn.nalpha() + wfn.nbeta() != nelec_cation:
            core.print_out(f"  GRAC cation from the {guess} guess rejected: {wfn.nalpha()}a/{wfn.nbeta()}b electrons, "
                           f"E = {energy:.10f} [Eh].\n")
            wfn = None
            continue
        core.print_out(f"  GRAC cation energy from the {guess} guess: {energy:.10f} [Eh]\n")
        if best is None or energy < best[0]:
            best = (energy, guess, wfn)  # drop the losing wavefunction before the next SCF
        wfn = None
    if best is None:
        raise ConvergenceError("GRAC cation SCF", core.get_option("SCF", "MAXITER"))
    energy, guess, wfn_cation = best
    core.print_out(f"  GRAC cation: using the {guess} guess state ({energy:.10f} [Eh]).\n")
    return wfn_cation


def compute_GRAC_shift(
    molecule: core.Molecule,
    sapt_dft_grac_convergence_tier: str,
    label: str,
    jk_obj: core.JK | None = None,
    results: dict | None = None,
    external_potentials: dict | None = None,
) -> float:
    """Compute the GRAC (gradient-regulated asymptotic correction) shift for a monomer.

    Estimates the ionization energy of the monomer by computing neutral
    and cation SCF energies, then determines the GRAC shift as the
    difference between the ionization energy and the DFT HOMO energy.
    Uses a tiered convergence strategy for robustness.

    Parameters
    ----------
    molecule : core.Molecule
        The monomer molecule.
    sapt_dft_grac_convergence_tier : str
        Convergence tier for GRAC computation (controls SCF settings).
    label : str
        Label identifying the monomer (e.g., ``'A'`` or ``'B'``).
    jk_obj : core.JK or None, optional
        Pre-built JK object, by default None.
    results : dict or None, optional
        Destination for computed intermediate QCVariables.
    external_potentials : dict or None, optional
        Monomer's own normalized potential, applied to both charge states.

    Returns
    -------
    float
        The GRAC shift value in Hartree.
    """
    optstash = p4util.OptionsState(
        ["SCF_TYPE"],
        ["SCF", "REFERENCE"],
        ["SCF", "DFT_GRAC_SHIFT"],
        ["SCF", "SAVE_JK"],
        ["SCF", "MAXITER"],
        ["SCF", "LEVEL_SHIFT"],
        ["SCF", "LEVEL_SHIFT_CUTOFF"],
        ["SCF", "SCF_INITIAL_ACCELERATOR"],
        ["SCF", "ORBITAL_OPTIMIZER_PACKAGE"],
        ["SCF", "GUESS"],
        ["BASIS"],
    )
    neutral_guess = core.get_option("SCF", "GUESS")

    monomer_label = label
    label = f"Monomer {label}"
    scf_kwargs = {}
    if external_potentials is not None:
        scf_kwargs["external_potentials"] = construct_external_potential_in_field_C([external_potentials])
    core.timer_on("SAPT(DFT):GRAC Shift " + label)
    try:
        dft_functional = core.get_option("SAPT", "SAPT_DFT_FUNCTIONAL")
        grac_basis = core.get_option("SAPT", "SAPT_DFT_GRAC_BASIS")
        if grac_basis != "AUTO":
            core.set_global_option("BASIS", grac_basis)

        core.print_out(
            f"Computing GRAC shift for {label} using {sapt_dft_grac_convergence_tier}..."
        )
        grac_options = sapt_dft_grac_convergence_tier_options[
            sapt_dft_grac_convergence_tier
        ]
        grac = None
        for options in grac_options:
            for key, val in options.items():
                core.set_local_option("SCF", key, val)
            core.set_local_option("SCF", "ORBITAL_OPTIMIZER_PACKAGE", "INTERNAL")
            # Need to get the initial and cation to estimate ionization energy for
            # GRAC shift
            mol_qcel_dict = molecule.to_schema(dtype=3)
            del mol_qcel_dict["fragment_charges"]
            del mol_qcel_dict["fragment_multiplicities"]
            del mol_qcel_dict["molecular_multiplicity"]

            mol_given = core.Molecule.from_schema(mol_qcel_dict)
            mol_qcel_dict["molecular_charge"] += 1
            mol_cation = core.Molecule.from_schema(mol_qcel_dict)

            core.print_out(
                f"\n\n  ==> GRAC {label} Given Molecule: charge={mol_given.molecular_charge()} mult={mol_given.multiplicity()} <==\n\n"
            )
            try:
                if mol_given.multiplicity() != 1:
                    core.set_local_option("SCF", "REFERENCE", "UHF")
                else:
                    core.set_local_option("SCF", "REFERENCE", "RHF")
                # Set SAVE_JK=True so we can reuse the JK object for the cation calc
                core.set_local_option("SCF", "SAVE_JK", True)
                wfn_given = run_scf(
                    dft_functional.lower(),
                    molecule=mol_given,
                    jk=jk_obj,
                    **scf_kwargs,
                )
                # We don't want to keep re-computing JK objects if we can avoid it
                if jk_obj is None:
                    jk_obj = wfn_given.jk()
                if mol_cation.multiplicity() != 1:
                    core.set_local_option("SCF", "REFERENCE", "UHF")
                else:
                    core.set_local_option("SCF", "REFERENCE", "RHF")
                core.print_out(
                    f"\n\n  ==> GRAC {label} Electron Removed Molecule: charge={mol_cation.molecular_charge()} mult={mol_cation.multiplicity()} <==\n\n"
                )
                if core.get_option("SAPT", "SAPT_DFT_GRAC_SEED_CATION"):
                    cation_kwargs = dict(scf_kwargs)
                    cation_kwargs["guess_wfn"] = wfn_given
                    wfn_cation = run_scf(
                        dft_functional.lower(),
                        molecule=mol_cation,
                        jk=jk_obj,
                        **cation_kwargs,
                    )
                else:
                    wfn_cation = _grac_cation_ground_state(
                        dft_functional, mol_cation, jk_obj, wfn_given, scf_kwargs
                    )
                core.set_local_option("SCF", "GUESS", neutral_guess)
            except ConvergenceError:
                core.set_local_option("SCF", "GUESS", neutral_guess)
                # A failed attempt's wavefunctions are still bound in this
                # function's scope, so without dropping them here they stay
                # resident -- grid data, collocation cache and all -- while the
                # next convergence tier allocates its own from the full budget.
                wfn_given = None
                wfn_cation = None
                if len(grac_options) == 1:
                    raise Exception(
                        "Convergence error in GRAC shift calculation, please try a different convergence tier."
                    )
                else:
                    core.print_out("Convergence error, trying next GRAC iteration...")
                continue
            occ_given = wfn_given.epsilon_a_subset(basis="SO", subset="OCC").to_array(
                dense=True
            )
            HOMO = np.amax(occ_given)

            E_given = wfn_given.energy()
            E_cation = wfn_cation.energy()
            grac = E_cation - E_given + HOMO
            if grac >= 1 or grac <= -1:
                raise ValueError(
                    f"The computed GRAC shift ({grac} [E_h]) for {label} exceeds the bounds of -1 < x < 1 and should not be used to approximate the ionization potential."
                    + (" Try disabling SAPT_DFT_GRAC_USE_EXT_POT."
                       if core.get_option("SAPT", "SAPT_DFT_GRAC_USE_EXT_POT") else "")
                )
            break
        if grac is None:
            raise ValueError(
                "Failed to converge the input monomer or its cation for computing the GRAC shift for Monomer" + label
            )
        core.print_out(f" GRAC shift {label}: {grac:.8f}\n")
        core.print_out(f" {E_given = :.8f}, {E_cation = :.8f}, {HOMO = :.8f}\n")
        def set_variable(key, value):
            core.set_variable(key, value)
            wfn_given.set_variable(key, value)
            if results is not None:
                results[key] = value

        if monomer_label == "A":
            set_variable("SAPT DFT GRAC MONOMER ENERGY A", E_given)  # P::e SAPT
            set_variable("SAPT DFT GRAC IONIZED MONOMER ENERGY A", E_cation)  # P::e SAPT
            set_variable("SAPT DFT GRAC HOMO A", HOMO)  # P::e SAPT
            set_variable("SAPT DFT GRAC IP A", E_cation - E_given)  # P::e SAPT
        elif monomer_label == "B":
            set_variable("SAPT DFT GRAC MONOMER ENERGY B", E_given)  # P::e SAPT
            set_variable("SAPT DFT GRAC IONIZED MONOMER ENERGY B", E_cation)  # P::e SAPT
            set_variable("SAPT DFT GRAC HOMO B", HOMO)  # P::e SAPT
            set_variable("SAPT DFT GRAC IP B", E_cation - E_given)  # P::e SAPT
        return grac
    finally:
        optstash.restore()
        core.timer_off("SAPT(DFT):GRAC Shift " + label)


def sapt_dft_header(
    sapt_dft_functional: str = "unknown",
    mon_a_shift: float | None = None,
    mon_b_shift: float | None = None,
    do_delta_hf: str = "N/A",
    jk_alg: str = "N/A",
) -> None:
    """Print the SAPT(DFT) calculation header and algorithm summary.

    Outputs a formatted banner and algorithm settings to the Psi4 output
    file, including the DFT functional, GRAC shifts, delta-HF flag, and
    JK algorithm.

    Parameters
    ----------
    sapt_dft_functional : str, optional
        Name of the DFT functional, by default ``'unknown'``.
    mon_a_shift : float or None, optional
        GRAC shift for monomer A, by default None.
    mon_b_shift : float or None, optional
        GRAC shift for monomer B, by default None.
    do_delta_hf : str, optional
        Whether delta-HF correction is applied, by default ``'N/A'``.
    jk_alg : str, optional
        JK algorithm type, by default ``'N/A'``.

    Returns
    -------
    None
    """
    # Print out the title and some information
    core.print_out("\n")
    core.print_out(
        "         ---------------------------------------------------------\n"
    )
    core.print_out(
        "         " + "SAPT(DFT): Intermolecular Interaction Segment".center(58) + "\n"
    )
    core.print_out("\n")
    core.print_out(
        "         " + "by Daniel G. A. Smith and Rob Parrish".center(58) + "\n"
    )
    core.print_out(
        "         ---------------------------------------------------------\n"
    )
    core.print_out("\n")

    core.print_out("  ==> Algorithm <==\n\n")
    core.print_out("   SAPT DFT Functional     %12s\n" % str(sapt_dft_functional))
    if mon_a_shift:
        core.print_out("   Monomer A GRAC Shift    %12.6f\n" % mon_a_shift)
    if mon_b_shift:
        core.print_out("   Monomer B GRAC Shift    %12.6f\n" % mon_b_shift)
    core.print_out("   Delta HF                %12s\n" % do_delta_hf)
    core.print_out("   JK Algorithm            %12s\n" % jk_alg)


def sapt_dft(
    dimer_wfn: core.Wavefunction,
    wfn_A: core.Wavefunction,
    wfn_B: core.Wavefunction,
    do_dft: bool = True,
    sapt_jk: core.JK | None = None,
    sapt_jk_B: core.JK | None = None,
    data: dict | None = None,
    print_header: bool = True,
    cleanup_jk: bool = True,
    delta_hf: bool = False,
    external_potentials: dict | None = None,
    do_delta_dft: bool = False,
    do_disp: bool = True,
    fsapt_induction_data: tuple | None = None,
    *,
    cuda_provider_factory=None,
    cuda_dispersion_block_size=24,
    cuda_dispersion_factor_cache_bytes=0,
) -> dict:
    """Compute the SAPT(DFT) interaction energy components.

    Primary algorithm for computing SAPT(DFT) interaction energy once
    monomer wavefunctions have been built. Computes electrostatics,
    exchange, induction, and dispersion components.

    Parameters
    ----------
    dimer_wfn : core.Wavefunction
        Dimer wavefunction providing the dimer basis set.
    wfn_A : core.Wavefunction
        Converged monomer A wavefunction.
    wfn_B : core.Wavefunction
        Converged monomer B wavefunction.
    do_dft : bool, optional
        Whether to use DFT-based exchange-correlation, by default True.
    sapt_jk : core.JK or None, optional
        Pre-built JK object for the dimer basis, by default None (built internally).
    sapt_jk_B : core.JK or None, optional
        Separate JK object for monomer B, by default None (uses ``sapt_jk``).
    data : dict or None, optional
        Pre-existing data dictionary to update, by default None.
    print_header : bool, optional
        Whether to print the SAPT(DFT) header, by default True.
    cleanup_jk : bool, optional
        Whether to finalize and clean up the JK object, by default True.
    delta_hf : bool, optional
        Whether to include the delta-HF correction, by default False.
    external_potentials : dict or None, optional
        External potentials for embedding calculations, by default None.
    do_delta_dft : bool, optional
        Whether to compute delta-DFT correction, by default False.
    do_disp : bool, optional
        Whether to compute dispersion, by default True.
    fsapt_induction_data : tuple or None, optional
        Private transport of SAPT0 monomer wavefunctions, cache, and scalar data
        used to partition CPHF induction with the FISAPT implementation.

    Returns
    -------
    dict
        Dictionary of SAPT(DFT) interaction energy components (in Hartree).

    Examples
    --------
    >>> dimer = psi4.geometry('''
    ...   Ne
    ...   --
    ...   Ar 1 6.5
    ...   units bohr
    ... ''')
    >>> psi4.set_options({"BASIS": "aug-cc-pVDZ"})
    >>> sapt_dimer, monomerA, monomerB = psi4.proc_util.prepare_sapt_molecule(
    ...     sapt_dimer, "dimer"
    ... )
    >>> psi4.set_options({"DFT_GRAC_SHIFT": 0.203293})
    >>> wfnA, energyA = psi4.energy("PBE0", molecule=monomerA, return_wfn=True)
    >>> psi4.set_options({"DFT_GRAC_SHIFT": 0.138264})
    >>> wfnB, energyB = psi4.energy("PBE0", molecule=monomerB, return_wfn=True)
    >>> wfnD = psi4.core.Wavefunction.build(sapt_dimer)
    >>> data = psi4.procrouting.sapt.sapt_dft(wfnD, wfnA, wfnB)
    """

    # Handle the input options
    if data is None:
        data = {}

    induction_type = core.get_option("SAPT", "SAPT_DFT_INDUCTION_TYPE").upper()
    fsapt_type = core.get_option("SAPT", "SAPT_DFT_DO_FSAPT").upper()
    use_cuda_dispersion = _automatic_cuda_dispersion(
        do_dft, do_disp, fsapt_type,
        einsums_available and core.get_option("SAPT", "SAPT_DFT_USE_EINSUMS"),
        cuda_provider_factory, external_potentials, cuda_dispersion_block_size,
        factor_cache_bytes=cuda_dispersion_factor_cache_bytes)
    _validate_einsums_dispersion(
        do_dft, do_disp, fsapt_type,
        einsums_available and core.get_option("SAPT", "SAPT_DFT_USE_EINSUMS"))
    if induction_type == "CPHF" and do_dft and "Ind20,r" not in data:
        raise ValidationError(
            "SAPT_DFT_INDUCTION_TYPE=CPHF reuses the SAPT0 induction terms computed by the "
            "SAPT(DFT) delta HF segment, which sapt_dft() does not run. Call "
            "energy('sapt(dft)') instead of sapt_dft() directly, or supply the SAPT0 "
            "induction terms in `data`."
        )
    if (
        induction_type == "CPHF"
        and do_dft
        and fsapt_type == "FISAPT"
        and fsapt_induction_data is None
    ):
        raise ValidationError(
            "SAPT_DFT_INDUCTION_TYPE=CPHF with FISAPT requires HF-backed fragment induction "
            "data from the SAPT0 segment. Call energy('sapt(dft)') instead of sapt_dft() directly."
        )
    if induction_type == "NONE" and delta_hf and "Delta HF Correction" not in data:
        # For SAPT(DFT) the delta HF segment owns the SAPT0 terms, so the
        # correction can only come from there. For SAPT(HF) the SAPT0
        # electrostatics and exchange are computed below in this very function,
        # so only the total HF interaction energy has to be handed in.
        if do_dft:
            raise ValidationError(
                "SAPT_DFT_INDUCTION_TYPE=NONE with delta HF needs the total SAPT0 induction "
                "produced by the SAPT(DFT) delta HF segment, which sapt_dft() does not run. "
                "Call energy('sapt(dft)') instead of sapt_dft() directly, or supply that "
                "total as 'Delta HF Correction' in `data`."
            )
        if "DHF VALUE" not in data:
            raise ValidationError(
                "SAPT_DFT_INDUCTION_TYPE=NONE with delta HF needs the total HF interaction "
                "energy produced by the delta HF segment, which sapt_dft() does not run. "
                "Call energy('sapt(dft)') instead of sapt_dft() directly, or supply it as "
                "'DHF VALUE' in `data`."
            )

    core.timer_on("SAPT(DFT):Build JK")
    if print_header:
        sapt_dft_header()

    # SAPT exchange terms are expectation values of the exact 1/r12 operator, so
    # they always use the full K. wK is needed only for the CPKS kernel of an
    # LRC monomer (RHF::twoel_Hx_full applies -x_alpha*K - x_beta*wK).
    lrc_A = wfn_A.functional().is_x_lrc()
    omega_A = wfn_A.functional().x_omega() if lrc_A else 0.0
    lrc_B = wfn_B.functional().is_x_lrc()
    omega_B = wfn_B.functional().x_omega() if lrc_B else 0.0

    def _build_sapt_jk(omega):
        jk_new = core.JK.build(dimer_wfn.basisset())
        jk_new.set_do_J(True)
        jk_new.set_do_K(True)
        if omega:
            jk_new.set_do_wK(True)
            jk_new.set_omega(omega)
        # SAPT reads J(), K() and wK() separately; wcombine folds x_alpha*K +
        # x_beta*wK into wK() and zeroes K(), which would silently destroy the
        # exchange terms.
        jk_new.set_wcombine(False)
        jk_new.initialize()
        jk_new.print_header()
        return jk_new

    if sapt_jk is None:
        core.print_out("\n   => Building SAPT JK object <= \n\n")
        sapt_jk = _build_sapt_jk(omega_A)
    else:
        # A JK handed down from the monomer SCF. Per jk.h, set_do_X() only takes
        # effect before initialize() -- calling set_do_wK() on a live object
        # leaves the erf-attenuated 3-index tensors unbuilt. So validate the
        # reused object and rebuild it if it cannot supply what we need.
        # A functional with x_alpha = 0 (wB97, wB97X-D3, ...) carries no full K
        # at all: its SCF JK was built with do_K = False. SAPT exchange needs
        # the full 1/r12 K regardless of the functional, so that object cannot
        # be reused either.
        has_K = sapt_jk.get_do_K()
        has_wK = (not lrc_A) or (
            sapt_jk.get_do_wK() and abs(sapt_jk.get_omega() - omega_A) < 1.0e-12
        )
        reusable = has_K and has_wK
        if not reusable:
            reason = "lacks K" if not has_K else "lacks wK at omega = %.4f" % omega_A
            core.print_out("\n   => Rebuilding SAPT JK object <= \n\n")
            core.print_out("      Reason: reused JK %s\n\n" % reason)
            sapt_jk = _build_sapt_jk(omega_A)
            wfn_A.set_jk(sapt_jk)
            wfn_B.set_jk(sapt_jk)
        elif sapt_jk.get_wcombine():
            raise ValidationError(
                "SAPT(DFT) cannot use a JK object with WCOMBINE enabled: it folds "
                "x_alpha*K + x_beta*wK into wK() and zeroes K(), but SAPT needs the "
                "full 1/r12 exchange matrix. Set WCOMBINE to false."
            )

    if lrc_A:
        if core.get_global_option("USE_CUEST"):
            raise ValidationError(
                "SAPT(DFT) with a range-separated SAPT_DFT_FUNCTIONAL is not supported under "
                "USE_CUEST: cuEST returns the full- and long-range exchange summed into a single "
                "K, so the separate K and wK the SAPT exchange formulas need are not available. "
                "Use a global hybrid (e.g. PBE0) for SAPT_DFT_FUNCTIONAL, or set USE_CUEST false."
            )
    else:
        # SAPT needs bare K, not the hybrid-weighted K used by the monomer SCF.
        # cuEST folds x_alpha into its DF plan (0.25 for PBE0), so these setters
        # must rebuild an inherited cuEST plan with weights (1, 0). CPU builders
        # already return bare K for global hybrids.
        sapt_jk.set_omega_alpha(1.0)
        sapt_jk.set_omega_beta(0.0)

    # Monomer B needs its own JK whenever its omega differs from the one sapt_jk
    # was built with -- including the case where A is not range separated at all.
    if lrc_B and omega_B != omega_A and sapt_jk_B is None:
        core.print_out("   => Monomer B: Building SAPT JK object <= \n\n")
        core.print_out("      Reason: MonomerA Omega != MonomerB Omega\n\n")
        sapt_jk_B = _build_sapt_jk(omega_B)

    use_einsums = core.get_option("SAPT", "SAPT_DFT_USE_EINSUMS")

    # Build SAPT cache
    if einsums_available and use_einsums:
        jk_terms = sapt_jk_terms_ein
        sapt_mp2 = sapt_mp2_terms_ein
    else:
        # If einsums is not available, need to conditionally stop einsums
        # without adding einsums_available and use_einsums to every check.
        use_einsums = False
        jk_terms = sapt_jk_terms
        sapt_mp2 = sapt_mp2_terms
    cache = jk_terms.build_sapt_jk_cache(
        dimer_wfn, wfn_A, wfn_B, sapt_jk, True, external_potentials
    )
    core.timer_off("SAPT(DFT):Build JK")

    # Electrostatics
    core.timer_on("SAPT(DFT):elst")
    do_fsapt = fsapt_type != "NONE"
    elst, extern_extern_IE = jk_terms.electrostatics(cache, True)
    data["extern_extern_IE"] = extern_extern_IE
    data.update(elst)
    core.timer_off("SAPT(DFT):elst")

    # Exchange
    core.timer_on("SAPT(DFT):exch")
    exch = jk_terms.exchange(cache, sapt_jk, True)
    data.update(exch)
    core.timer_off("SAPT(DFT):exch")

    # Induction
    core.timer_on("SAPT(DFT):ind")
    if induction_type == "CPKS" or (induction_type == "CPHF" and not do_dft):
        keep_lr = core.get_option("SAPT", "SAPT_DFT_IND_LR_EXCH_KERNEL")
        with _without_lr_exchange_kernel([wfn_A, wfn_B], active=do_dft and not keep_lr):
            ind = jk_terms.induction(
                cache,
                sapt_jk,
                True,
                sapt_jk_B=sapt_jk_B,
                maxiter=core.get_option("SAPT", "MAXITER"),
                conv=core.get_option("SAPT", "CPHF_R_CONVERGENCE"),
                Sinf=core.get_option("SAPT", "DO_IND_EXCH_SINF"),
            )
        data.update(ind)
    else:
        core.print_out(f"\n   SAPT(DFT) induction skipped ({induction_type}).\n")

    # Nested timer: callers reporting disjoint term costs must subtract this
    # interval from :ind. For HF-reference SAPT0 the additional dimer SCF is
    # separately timed above; the monomer references are shared by all terms.
    if delta_hf:
        core.timer_on("SAPT(DFT):delta HF assembly")
    if induction_type == "NONE":
        if delta_hf:
            if "Delta HF Correction" not in data:
                # SAPT(HF): the delta HF segment computed only the HF dimer and
                # monomer energies, so build the induction-carrying correction
                # here from the electrostatics and exchange just computed. This
                # is the same expression the SAPT(DFT) delta HF segment uses.
                data["Delta HF Correction"] = data["DHF VALUE"] - (
                    data["Elst10,r"] + data["Exch10"]
                )
            core.set_variable("SAPT(DFT) Delta HF", data["Delta HF Correction"])
    elif delta_hf and "Delta HF Correction" not in data:
        total_sapt = (
            data["Elst10,r"] + data["Exch10"] + data["Ind20,r"] + data["Exch-Ind20,r"]
        )
        sapt_hf_delta = data["DHF VALUE"] - total_sapt
        core.set_variable("SAPT(DFT) Delta HF", sapt_hf_delta)
        data["Delta HF Correction"] = sapt_hf_delta
    if delta_hf:
        core.timer_off("SAPT(DFT):delta HF assembly")

    # Set Delta DFT for SAPT(DFT) if requested
    if do_delta_dft:
        base_ind = (
            0.0
            if induction_type == "NONE"
            else data["Ind20,r"] + data["Exch-Ind20,r"]
        )
        sapt_dft_elst_exch_indu = data["Elst10,r"] + data["Exch10"] + base_ind
        sapt_dft_delta = data["DFT IE"] - sapt_dft_elst_exch_indu
        core.set_variable("SAPT(DFT) Delta DFT", sapt_dft_delta)
        data["Delta DFT Correction"] = core.variable("SAPT(DFT) Delta DFT")

    core.timer_off("SAPT(DFT):ind")

    # Use DFHelper before deleting the JK object for dispersion
    if do_fsapt and use_cuda_dispersion:
        from .sapt_cuest_integrals import default_cuda_provider_factory
        effective_provider_factory = cuda_provider_factory or default_cuda_provider_factory

        def _release_sapt_jk():
            nonlocal cleanup_jk
            if cleanup_jk:
                core.print_out("\n   => Finalizing SAPT JK object before GPU RIFIT dispersion <= \n\n")
                sapt_jk.finalize()
                core.release_freed_memory()
                cleanup_jk = False

        core.timer_on("SAPT(DFT): GPU F-SAPT")
        cache, fragment_data = jk_terms.fisapt_cuda(
            cache, dimer_wfn, wfn_A, wfn_B, provider_factory=effective_provider_factory,
            block_size=cuda_dispersion_block_size, scalars=data,
            factor_cache_bytes=cuda_dispersion_factor_cache_bytes,
            external_potentials=external_potentials,
            release_sapt_jk=_release_sapt_jk)
        dimer_wfn._sapt_cuda_fisapt_execution = fragment_data.pop("FISAPT execution")
        data.update(fragment_data)
        core.timer_off("SAPT(DFT): GPU F-SAPT")
    elif do_fsapt and fsapt_type == "SAPTDFT" and use_einsums:
        core.timer_on("SAPT(DFT):Localize Orbitals")
        jk_terms.localization(cache, dimer_wfn)
        core.timer_off("SAPT(DFT):Localize Orbitals")
        core.timer_on("SAPT(DFT):Partition")
        cache = jk_terms.partition(cache, dimer_wfn)
        core.timer_off("SAPT(DFT):Partition")

        core.timer_on("SAPT(DFT): F-SAPT Localization (IBO)")
        jk_terms.flocalization(cache, dimer_wfn)
        core.timer_off("SAPT(DFT): F-SAPT Localization (IBO)")
        # Primary return is stored as cache['Elst_AB']
        core.timer_on("SAPT(DFT): F-SAPT Electrostatics")
        cache = jk_terms.felst(
            cache,
            elst["Elst10,r"] + extern_extern_IE,
            dimer_wfn,
            wfn_A,
            wfn_B,
            sapt_jk,
            True,
        )
        core.timer_off("SAPT(DFT): F-SAPT Electrostatics")
        core.timer_on("SAPT(DFT): F-SAPT Exchange")
        cache = jk_terms.fexch(
            cache,
            exch["Exch10(S^2)"],
            exch["Exch10"],
            dimer_wfn,
            wfn_A,
            wfn_B,
            sapt_jk,
            True,
        )
        core.timer_off("SAPT(DFT): F-SAPT Exchange")

        core.timer_on("SAPT(DFT): F-SAPT Induction")
        cache = jk_terms.find(cache, data, dimer_wfn, wfn_A, wfn_B, sapt_jk, True)
        core.timer_off("SAPT(DFT): F-SAPT Induction")

    elif do_fsapt:
        if fsapt_type == "SAPTDFT":
            core.print_out(
                "\n  => Einsums is not available, switching to using FISAPT0 object for FSAPT <= \n\n"
            )

        # Build auxiliary basis for FISAPT
        aux_basis = core.BasisSet.build(
            dimer_wfn.molecule(),
            "DF_BASIS_MP2",
            core.get_option("DFMP2", "DF_BASIS_MP2"),
            "RIFIT",
            core.get_global_option("BASIS"),
        )

        # Partition CPHF induction with a short-lived HF-backed FISAPT object.
        # Destroy it before constructing the DFT-backed object so their DFHelper
        # scratch tensors cannot alias one another.
        induction_matrices = None
        if fsapt_induction_data is not None:
            hf_wfn_A, hf_wfn_B, hf_cache, hf_scalars = fsapt_induction_data
            core.timer_on("SAPT(DFT): F-SAPT Induction")
            hf_FISAPT_obj = saptdft_fisapt.setup_fisapt_object(
                dimer_wfn,
                hf_wfn_A,
                hf_wfn_B,
                hf_cache,
                hf_scalars,
                aux_basis,
                do_flocalize=True,
            )
            # felst() initializes the shared DFHelper state consumed by find();
            # fexch() mirrors the complete FISAPT setup used by an HF-functional run.
            hf_FISAPT_obj.felst()
            hf_FISAPT_obj.fexch()
            hf_FISAPT_obj.find()
            hf_matrices = hf_FISAPT_obj.matrices()
            induction_matrices = {
                key: hf_matrices[key].clone()
                for key in ("IndAB_AB", "IndBA_AB", "sIndAB_AB", "sIndBA_AB")
                if key in hf_matrices
            }
            # The orbital rows/columns above follow the HF localized orbitals, whose
            # order and atomic populations differ from the KS ones in Qocc0A/B.
            # Keep the HF populations so fsapt.py assigns them with their own Q.
            induction_matrices["IndQocc0A"] = hf_matrices["Qocc0A"].clone()
            induction_matrices["IndQocc0B"] = hf_matrices["Qocc0B"].clone()
            del hf_FISAPT_obj
            core.timer_off("SAPT(DFT): F-SAPT Induction")

            # FISAPT setup expects these exchange-induction Coulomb
            # intermediates even though the DFT-backed find() is skipped.
            cache["J_P_A"] = hf_cache["J_P_A"]
            cache["J_P_B"] = hf_cache["J_P_B"]

        # Create single FISAPT object with do_flocalize=True to handle IBO localization internally.
        core.timer_on("SAPT(DFT): F-SAPT Setup + Localization (IBO)")
        FISAPT_obj = saptdft_fisapt.setup_fisapt_object(
            dimer_wfn, wfn_A, wfn_B, cache, data, aux_basis, do_flocalize=True
        )
        core.timer_off("SAPT(DFT): F-SAPT Setup + Localization (IBO)")

        empirical_fragments = (not do_disp and core.get_global_option("USE_CUEST")
                               and not core.get_option("FISAPT", "FISAPT_FSAPT_IND_RESPONSE"))
        reuse_jk = empirical_fragments and FISAPT_obj.reuse_sapt_jk(sapt_jk)
        if empirical_fragments and cleanup_jk and not reuse_jk:
            sapt_jk.finalize()
            core.release_freed_memory()
            cleanup_jk = False
        try:
            with p4util.timer("SAPT(DFT): F-SAPT Electrostatics"):
                FISAPT_obj.felst()
            with p4util.timer("SAPT(DFT): F-SAPT Exchange"):
                FISAPT_obj.fexch()
            with p4util.timer("SAPT(DFT): F-SAPT Induction"):
                if induction_matrices is None:
                    coupled_ks = _fsapt_coupled_ks_induction()
                    if coupled_ks:
                        _check_fsapt_coupled_ks_induction(external_potentials)
                        # find() solves with these monomers' own Hessians, XC kernel included.
                        FISAPT_obj.set_cpks_monomers(wfn_A, wfn_B)
                    # The per-source solve must use the kernel of the SAPT(DFT) induction total it sums to.
                    keep_lr = core.get_option("SAPT", "SAPT_DFT_IND_LR_EXCH_KERNEL")
                    with _without_lr_exchange_kernel([wfn_A, wfn_B], active=coupled_ks and do_dft and not keep_lr):
                        FISAPT_obj.find()
                else:
                    FISAPT_obj.set_matrix(induction_matrices)
        finally:
            if reuse_jk and cleanup_jk:
                sapt_jk.finalize()
                core.release_freed_memory()
                cleanup_jk = False
        matrices = FISAPT_obj.matrices()
        for k, v in matrices.items():
            cache[k] = v

    # Blow away JK object before doing MP2 for memory considerations
    if cleanup_jk:
        core.print_out("\n   => Finalizing SAPT JK object to free memory <= \n\n")
        sapt_jk.finalize()
        core.release_freed_memory()

    if do_disp:
        # Hybrid xc kernel check
        do_hybrid = core.get_option("SAPT", "SAPT_DFT_DO_HYBRID")
        is_x_hybrid = wfn_B.functional().is_x_hybrid()
        # SAPT_DFT_DISP_LR_EXCH_KERNEL false treats an LRC functional as its global part only:
        # (1 - x_alpha) full-range ALDA + x_alpha K, no erfc-LDA and no wK.
        is_x_lrc = wfn_B.functional().is_x_lrc() and core.get_option("SAPT", "SAPT_DFT_DISP_LR_EXCH_KERNEL")
        if wfn_B.functional().is_x_lrc() and not is_x_lrc:
            core.print_out("   FDDS kernel: long-range exact exchange omitted (SAPT_DFT_DISP_LR_EXCH_KERNEL false)\n")
        hybrid_specified = core.has_option_changed("SAPT", "SAPT_DFT_DO_HYBRID")
        if do_hybrid:
            # An LRC functional with no global exact exchange (LC-wPBE, wB97: x_alpha = 0,
            # x_beta = 1) is not is_x_hybrid(), but its kernel still needs the long-range wK.
            is_hybrid = is_x_hybrid or is_x_lrc
        else:
            is_hybrid = False

        # Dispersion
        core.timer_on("SAPT(DFT):disp")

        primary_basis = wfn_A.basisset()
        aux_basis = core.BasisSet.build(
            dimer_wfn.molecule(),
            "DF_BASIS_MP2",
            core.get_option("DFMP2", "DF_BASIS_MP2"),
            "RIFIT",
            core.get_global_option("BASIS"),
        )

        if do_dft:
            core.timer_on("FDDS disp")
            core.print_out("\n")
            x_alpha = wfn_B.functional().x_alpha()
            x_beta = wfn_B.functional().x_beta() if is_x_lrc else 0.0
            omega = wfn_B.functional().x_omega() if is_x_lrc else 0.0
            if not is_hybrid:
                x_alpha = 0.0
                x_beta = 0.0
            fdds_disp = sapt_mp2.df_fdds_dispersion(
                primary_basis, aux_basis, cache, is_hybrid, x_alpha, x_beta, is_x_lrc, omega
            )
            data.update(fdds_disp)
            nfrozen_A = 0
            nfrozen_B = 0
            core.timer_off("FDDS disp")
        else:
            # this is where we actually need to figure out the number of
            # frozen-core orbitals
            # if SAPT_DFT_MP2_DISP_ALG == FISAPT, the code will not figure it
            # out on its own
            nfrozen_A = wfn_A.basisset().n_frozen_core(
                core.get_global_option("FREEZE_CORE"), wfn_A.molecule()
            )
            nfrozen_B = wfn_B.basisset().n_frozen_core(
                core.get_global_option("FREEZE_CORE"), wfn_B.molecule()
            )

        if not do_fsapt:
            core.timer_on("MP2 disp")
            if use_cuda_dispersion:
                from .sapt_cuest_integrals import default_cuda_provider_factory
                effective_provider_factory = cuda_provider_factory or default_cuda_provider_factory
                mp2_disp = jk_terms.dispersion0_cuda(
                    cache, dimer_wfn, provider_factory=effective_provider_factory,
                    nfrozen_A=nfrozen_A, nfrozen_B=nfrozen_B,
                    block_size=cuda_dispersion_block_size, do_print=True,
                    factor_cache_bytes=cuda_dispersion_factor_cache_bytes)
                # Keep structured diagnostics out of scalar QCVariables.
                dimer_wfn._sapt_cuda_dispersion_execution = mp2_disp.pop("Disp0 execution", {})
            elif core.get_option("SAPT", "SAPT_DFT_MP2_DISP_ALG") == "EINSUMS":
                mp2_disp = sapt_mp2.df_mp2_einsums_dispersion(
                    dimer_wfn, cache, nfrozen_A, nfrozen_B, do_print=True)
            elif core.get_option("SAPT", "SAPT_DFT_MP2_DISP_ALG") == "FISAPT":
                mp2_disp = sapt_mp2.df_mp2_fisapt_dispersion(
                    wfn_A,
                    primary_basis,
                    aux_basis,
                    cache,
                    nfrozen_A,
                    nfrozen_B,
                    do_print=True,
                )
            else:
                mp2_disp = sapt_mp2.df_mp2_sapt_dispersion(
                    dimer_wfn,
                    wfn_A,
                    wfn_B,
                    primary_basis,
                    aux_basis,
                    cache,
                    do_print=True,
                )
            core.timer_off("MP2 disp")
            data.update(mp2_disp)

        # Exchange-dispersion scaling
        if do_dft:
            exch_disp_scheme = core.get_option(
                "SAPT", "SAPT_DFT_EXCH_DISP_SCALE_SCHEME"
            )
            core.print_out("    %-33s % s\n" % ("Scaling Scheme", exch_disp_scheme))
            if exch_disp_scheme == "NONE":
                data["Exch-Disp20,r"] = data["Exch-Disp20,u"]
            elif exch_disp_scheme == "FIXED":
                exch_disp_scale = core.get_option(
                    "SAPT", "SAPT_DFT_EXCH_DISP_FIXED_SCALE"
                )
                core.print_out(
                    "    %-28s % 10.3f\n" % ("Scaling Factor", exch_disp_scale)
                )
                data["Exch-Disp20,r"] = exch_disp_scale * data["Exch-Disp20,u"]
            elif exch_disp_scheme == "DISP":
                exch_disp_scale = data["Disp20"] / data["Disp20,u"]
                data["Exch-Disp20,r"] = exch_disp_scale * data["Exch-Disp20,u"]
            if exch_disp_scheme != "NONE":
                core.print_out(
                    print_sapt_var(
                        "Est. Exch-Disp20,r", data["Exch-Disp20,r"], short=True
                    )
                    + "\n"
                )

        core.timer_off("SAPT(DFT):disp")

    # Now do F-SAPT on dispersion if requested
    if do_fsapt and use_cuda_dispersion:
        pass  # All fragment terms, including dispersion, consumed the same device IBO gauge above.
    elif do_fsapt and fsapt_type == "SAPTDFT" and use_einsums:
        if do_disp:
            core.timer_on("SAPT(DFT): F-SAPT Dispersion")
            cache = jk_terms.fdisp0(
                cache, data, dimer_wfn, wfn_A, wfn_B, sapt_jk, do_print=True
            )
            data["Exch-Disp20,u"] = cache["Exch-Disp20,u"]
            data["Disp20,u"] = cache["Disp20,u"]
            core.timer_off("SAPT(DFT): F-SAPT Dispersion")
    elif do_fsapt and do_disp:
        core.timer_on("SAPT(DFT): F-SAPT Dispersion")
        FISAPT_obj.fdisp()
        core.timer_off("SAPT(DFT): F-SAPT Dispersion")
        FISAPT_obj.fdrop(external_potentials)
        scalars = FISAPT_obj.scalars()
        data["Exch-Disp20,u"] = scalars["Exch-Disp20"]
        data["Disp20,u"] = scalars["Disp20"]
        matrices = FISAPT_obj.matrices()
        for k, v in matrices.items():
            cache[k] = v
    elif do_fsapt and fsapt_type == "FISAPT":
        matrices = FISAPT_obj.matrices()
        for k, v in matrices.items():
            cache[k] = v
        FISAPT_obj.fdrop(external_potentials)

    sapt_dft_D4_IE = core.get_option("SAPT", "SAPT_DFT_D4_IE")
    sapt_dft_D3_IE = core.get_option("SAPT", "SAPT_DFT_D3_IE")
    if do_fsapt and (
        sapt_dft_D4_IE or sapt_dft_D3_IE
    ):
        cache["FSAPT_EMPIRICAL_DISP"] = core.Matrix.from_array(
            data["FSAPT_EMPIRICAL_DISP"]
        )

    # Print out final data
    core.print_out("\n")
    core.print_out(
        print_sapt_dft_summary(
            data,
            "SAPT(DFT)",
            dimer_wfn=dimer_wfn,
            do_dft=do_dft,
            do_disp=do_disp,
            do_delta_dft=do_delta_dft,
            induction_type=induction_type,
        )
    )

    # because FISAPT_obj drop sets core variables, avoid setting them twice
    if (core.get_option("FISAPT", "FISAPT_FSAPT_FILEPATH").upper() != "NONE"
            and do_fsapt and not use_cuda_dispersion):
        FISAPT_obj = saptdft_fisapt.drop_saptdft_variables(
            dimer_wfn, wfn_A, wfn_B, cache, data
        )
    elif do_fsapt:
        def _set_fsapt_var(label, value):
            core.set_variable(label, value)
            dimer_wfn.set_variable(label, value)

        _set_fsapt_var("FSAPT_QA", cache["Qocc0A"])
        _set_fsapt_var("FSAPT_QB", cache["Qocc0B"])
        if "IndQocc0A" in cache:
            _set_fsapt_var("FSAPT_IND_QA", cache["IndQocc0A"])
            _set_fsapt_var("FSAPT_IND_QB", cache["IndQocc0B"])
        _set_fsapt_var("FSAPT_ELST_AB", cache["Elst_AB"])
        _set_fsapt_var(
            "FSAPT_AB_SIZE", np.array(cache["Elst_AB"].np.shape).reshape(1, -1)
        )
        _set_fsapt_var("FSAPT_EXCH_AB", cache["Exch_AB"])
        _set_fsapt_var("FSAPT_INDAB_AB", cache["IndAB_AB"])
        _set_fsapt_var("FSAPT_INDBA_AB", cache["IndBA_AB"])
        # No FSAPT dispersion (empirical, or SAPT_DFT_DO_DISP off): zero Disp_AB, as the file path does.
        if "Disp_AB" in cache and not (sapt_dft_D4_IE or sapt_dft_D3_IE):
            _set_fsapt_var("FSAPT_DISP_AB", cache["Disp_AB"])
        else:
            disp_ab = cache["Elst_AB"].clone()
            disp_ab.zero()
            _set_fsapt_var("FSAPT_DISP_AB", disp_ab)
        if sapt_dft_D4_IE or sapt_dft_D3_IE:
            _set_fsapt_var("FSAPT_EMPIRICAL_DISP", cache["FSAPT_EMPIRICAL_DISP"])
        if use_cuda_dispersion and core.get_option("FISAPT", "FISAPT_FSAPT_FILEPATH").upper() != "NONE":
            jk_terms.fisapt_cuda_drop(cache, dimer_wfn, external_potentials=external_potentials)
    if do_fsapt and external_potentials:
        # The fragment analysis uses these centers to include the external
        # row/column in its functional-group totals. Coordinates are in bohr.
        for side, field in external_potentials.items():
            if field:
                centers = [row[1:4] for kind in ("points", "diffuse") for row in field.get(kind, [])]
                if centers:
                    dimer_wfn.set_variable(f"FSAPT_EXTERN_POTENTIAL_{side}", np.asarray(centers))
    return data


def run_sf_sapt(name: str, **kwargs) -> core.Wavefunction:
    """Run the spin-flip SAPT (SF-SAPT) interaction energy calculation.

    Top-level driver for SF-SAPT calculations. Prepares the dimer
    molecule, runs monomer SCF computations, and computes the SF-SAPT
    interaction energy components.

    Parameters
    ----------
    name : str
        Name of the SF-SAPT method (e.g., ``'sf-sapt'``).
    **kwargs
        Additional keyword arguments. Recognized keys include ``ref_wfn``
        (reference wavefunction), ``molecule`` (molecular system).

    Returns
    -------
    core.Wavefunction
        The dimer wavefunction with SF-SAPT results stored as variables.
    """
    optstash = p4util.OptionsState(
        ["SCF_TYPE"],
        ["SCF", "REFERENCE"],
        ["SCF", "DFT_GRAC_SHIFT"],
        ["SCF", "SAVE_JK"],
    )

    core.tstart()

    # Alter default algorithm
    if not core.has_global_option_changed("SCF_TYPE"):
        core.set_global_option("SCF_TYPE", "DF")

    core.prepare_options_for_module("SAPT")

    # Get the molecule of interest
    ref_wfn = kwargs.get("ref_wfn", None)
    if ref_wfn is None:
        sapt_dimer = kwargs.pop("molecule", core.get_active_molecule())
    else:
        core.print_out(
            'Warning! SAPT argument "ref_wfn" is only able to use molecule information.'
        )
        sapt_dimer = ref_wfn.molecule()

    sapt_dimer, monomerA, monomerB = proc_util.prepare_sapt_molecule(
        sapt_dimer, "dimer"
    )

    # Print out the title and some information
    core.print_out("\n")
    core.print_out(
        "         ---------------------------------------------------------\n"
    )
    core.print_out("         " + "Spin-Flip SAPT Procedure".center(58) + "\n")
    core.print_out("\n")
    core.print_out(
        "         " + "by Daniel G. A. Smith and Konrad Patkowski".center(58) + "\n"
    )
    core.print_out(
        "         ---------------------------------------------------------\n"
    )
    core.print_out("\n")

    core.print_out("  ==> Algorithm <==\n\n")
    core.print_out(
        "   JK Algorithm            %12s\n" % core.get_option("SCF", "SCF_TYPE")
    )
    core.print_out("\n")
    core.print_out("   Required computations:\n")
    core.print_out("     HF  (Monomer A)\n")
    core.print_out("     HF  (Monomer B)\n")
    core.print_out("\n")

    if core.get_option("SCF", "REFERENCE") != "ROHF":
        raise ValidationError(
            "Spin-Flip SAPT currently only supports restricted open-shell references."
        )

    # Run the two monomer computations
    core.IO.set_default_namespace("dimer")

    core.set_global_option("DF_INTS_IO", "SAVE")

    # Compute dimer wavefunction
    wfn_A = scf_helper(
        "SCF", molecule=monomerA, banner="SF-SAPT: HF Monomer A", **kwargs
    )

    core.set_global_option("SAVE_JK", True)
    wfn_B = scf_helper(
        "SCF", molecule=monomerB, banner="SF-SAPT: HF Monomer B", **kwargs
    )
    sapt_jk = wfn_B.jk()
    core.set_global_option("SAVE_JK", False)
    core.print_out("\n")
    core.print_out(
        "         ---------------------------------------------------------\n"
    )
    core.print_out(
        "         " + "Spin-Flip SAPT Exchange and Electrostatics".center(58) + "\n"
    )
    core.print_out("\n")
    core.print_out(
        "         " + "by Daniel G. A. Smith and Konrad Patkowski".center(58) + "\n"
    )
    core.print_out(
        "         ---------------------------------------------------------\n"
    )
    core.print_out("\n")

    sf_data = sapt_sf_terms.compute_sapt_sf(sapt_dimer, sapt_jk, wfn_A, wfn_B)

    # Print the results
    core.print_out("   Spin-Flip SAPT Results\n")
    core.print_out("  " + "-" * 103 + "\n")

    for key, value in sf_data.items():
        value = sf_data[key]
        print_vals = (
            key,
            value * 1000,
            value * constants.hartree2kcalmol,
            value * constants.hartree2kJmol,
        )
        string = (
            "    %-26s % 15.8f [mEh] % 15.8f [kcal/mol] % 15.8f [kJ/mol]\n" % print_vals
        )
        core.print_out(string)
    core.print_out("  " + "-" * 103 + "\n\n")

    dimer_wfn = core.Wavefunction.build(sapt_dimer, wfn_A.basisset())

    # Set variables
    psivar_tanslator = {
        "Elst10": "SAPT ELST ENERGY",
        "Exch10(S^2) [diagonal]": "SAPT EXCH10(S^2),DIAGONAL ENERGY",
        "Exch10(S^2) [off-diagonal]": "SAPT EXCH10(S^2),OFF-DIAGONAL ENERGY",
        "Exch10(S^2) [highspin]": "SAPT EXCH10(S^2),HIGHSPIN ENERGY",
    }

    for k, v in sf_data.items():
        psi_k = psivar_tanslator[k]

        dimer_wfn.set_variable(psi_k, v)
        core.set_variable(psi_k, v)

    # Copy over highspin
    core.set_variable("SAPT EXCH ENERGY", sf_data["Exch10(S^2) [highspin]"])

    core.tstop()
    optstash.restore()

    return dimer_wfn

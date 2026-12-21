"""GPU FISAPT fragment terms, HF response, scaling, and bounded HF workflow.

Combines:
- Localized-pair dispersion primitives (occupied_transform, localized_dispersion_block)
- Fragment electrostatics (felst_device, scatter_matrix, sum_values, validated_active_atoms)
- First-order S^2 fragment exchange (fexch_device)
- Memory-budgeted resident singlet HF response (HFResponseOperator)
- Uncoupled and coupled directional fragment induction (ind20u_device, find20u_device,
  coupled_find_device)
- Final fragment matrix cuBLAS normalization (scale_factor, apply_scale)
- Top-level bounded HF fragment workflow (fragment_terms, HF_FIELDS)

All localization, integral, response and term numerics are native FP64 GPU work
on one CUDA session and one resident IBO gauge. No CPU factors, arithmetic
fallback or CuPy is used.
"""
from dataclasses import dataclass
import math
import time

import numpy as np

from .sapt_cuda_runtime import (
    CuESTDFMOProvider,
    CuESTOverlapBlocks,
    CuESTPointPotential,
    DeviceArray,
    check_dfmo_matches_scf_df_mode,
    cleanup as _cleanup,
    default_cuda_provider_factory,
    require_spherical_basis,
)
from .sapt_dispersion_cuda import (
    DeviceMath,
    _available_device_bytes,
    blocked_device_dispersion,
    prepare_hf,
)
from .sapt_fisapt_ibo_cuda import (
    CuSolverSymmetricPower,
    _rotations,
    build_iao_device,
    localize_iao_device,
    prepare_iao_metrics,
    validate_rotations,
)


HF_FIELDS = ("S", "D_A", "P_A", "V_A", "J_A", "K_A", "D_B", "P_B", "V_B", "J_B", "K_B", "K_O",
             "Cocc_A", "Cocc_B", "Cvir_A", "Cvir_B")
IND_FIELDS = ("S", "D_A", "D_B", "V_A", "V_B", "J_A", "J_B", "K_A", "K_B", "J_O", "K_O")


# ---------------------------------------------------------------------------
# Localized-pair dispersion primitives
# ---------------------------------------------------------------------------

def occupied_transform(session, value, ua, ub, R, S, *, scratch=None, out=None):
    """Y[r,l,s,k] = sum_ab UA[a,l] X[r,a,s,b] UB[b,k], on GPU without permutes.

    Uses a 2D GEMM for UB and a single strided-batched GEMM (batch=R) for UA^T.
    When caller-owned ``scratch`` and ``out`` views are supplied, executes with
    zero allocations and zero scope synchronizations.
    """
    A, B = _rotations(session, ua, ub)
    m = DeviceMath(session)
    m.require(value)
    if (type(R) is not int or type(S) is not int or min(R, S) < 1
            or value.shape != (R * A, S * B)):
        raise ValueError("Wrong virtual/occupied block layout for localization")
    if out is not None:
        m.require(out)
        if out.shape != value.shape:
            raise ValueError("Wrong localized transform output shape")
    if scratch is not None:
        m.require(scratch)
        if scratch.size < value.size:
            raise ValueError("Localized transform scratch buffer too small")
        right_view = scratch.view((R * A * S, B))
        output = session.empty(value.shape) if out is None else out
        session.gemm(value.view((R * A * S, B)), ub, out=right_view)
        session.gemm_batched(ua, right_view.view((R, A, S * B)), transpose_left=True,
                             out=output.view((R, A, S * B)))
        return output
    output = session.empty(value.shape) if out is None else out
    with session.scope():
        right = session.gemm(value.view((R * A * S, B)), ub)
        session.gemm_batched(ua, right.view((R, A, S * B)), transpose_left=True,
                             out=output.view((R, A, S * B)))
    return output


def localized_dispersion_block(session, v, direct, crossed, energies, ua, ub,
                               disp, exch, *, R, S, r0=0, s0=0,
                               pre_localized_xw=False, workspace=None):
    """Accumulate signed localized occupied pairs for one canonical (r,s) block.

    Inputs must follow validated HF preparation and validate_rotations(). All
    orbital rotations and amplitude/reduction numerics remain on this session.
    Crossed W retains its independent [s,a,r,b] layout. When ``pre_localized_xw``
    is True, ``direct`` and ``crossed`` are already in the localized occupied
    basis and only ``t`` and ``v`` are transformed.
    """
    A, B = _rotations(session, ua, ub)
    if (any(type(i) is not int for i in (R, S, r0, s0)) or min(R, S) < 1 or min(r0, s0) < 0
            or set(energies) != set("arbs") or type(pre_localized_xw) is not bool):
        raise ValueError("Invalid localized dispersion block metadata")
    m = DeviceMath(session)
    for value in (v, direct, crossed, disp, exch, *energies.values()):
        m.require(value)
    if (v.shape != (R * A, S * B) or direct.shape != v.shape or crossed.shape != (S * A, R * B)
            or disp.shape != (A, B) or exch.shape != (A, B)
            or energies["a"].shape != (A,) or energies["b"].shape != (B,)
            or len(energies["r"].shape) != 1 or len(energies["s"].shape) != 1
            or energies["r"].size < r0 + R or energies["s"].size < s0 + S):
        raise ValueError("Wrong localized dispersion input shapes")
    reduce_grid = min(65535, A * ((B + 31) // 32))
    if workspace is not None:
        if pre_localized_xw:
            t_buf, tmp1 = workspace
            t = t_buf.view(v.shape)
            session.launch("make_amplitudes", min(65535, (v.size + 255) // 256), 256,
                           [A, B, R, S, r0, s0, energies["a"], energies["b"], energies["r"], energies["s"], v, t])
            # Rotate T in place via tmp1, then rotate V in place via tmp1 (non-aliasing).
            session.gemm(t.view((R * A * S, B)), ub, out=tmp1.view((R * A * S, B)))
            session.gemm_batched(ua, tmp1.view((R, A, S * B)), transpose_left=True, out=t.view((R, A, S * B)))
            session.gemm(v.view((R * A * S, B)), ub, out=tmp1.view((R * A * S, B)))
            session.gemm_batched(ua, tmp1.view((R, A, S * B)), transpose_left=True, out=v.view((R, A, S * B)))
            session.launch("reduce_localized_dispersion", reduce_grid, 256,
                           [A, B, R, S, t, v, direct, crossed, disp, exch])
            return
        t_buf, tmp1, xl_buf, wl_buf = workspace
        t = t_buf.view(v.shape)
        xl = xl_buf.view(v.shape)
        wl = wl_buf.view(crossed.shape)
        session.launch("make_amplitudes", min(65535, (v.size + 255) // 256), 256,
                       [A, B, R, S, r0, s0, energies["a"], energies["b"], energies["r"], energies["s"], v, t])
        session.gemm(t.view((R * A * S, B)), ub, out=tmp1.view((R * A * S, B)))
        session.gemm_batched(ua, tmp1.view((R, A, S * B)), transpose_left=True, out=t.view((R, A, S * B)))
        session.gemm(v.view((R * A * S, B)), ub, out=tmp1.view((R * A * S, B)))
        session.gemm_batched(ua, tmp1.view((R, A, S * B)), transpose_left=True, out=v.view((R, A, S * B)))
        occupied_transform(session, direct, ua, ub, R, S, scratch=tmp1, out=xl)
        occupied_transform(session, crossed, ua, ub, S, R, scratch=tmp1, out=wl)
        session.launch("reduce_localized_dispersion", reduce_grid, 256,
                       [A, B, R, S, t, v, xl, wl, disp, exch])
        return
    with session.scope():
        t = session.empty(v.shape)
        session.launch("make_amplitudes", min(65535, (v.size + 255) // 256), 256,
                       [A, B, R, S, r0, s0, energies["a"], energies["b"], energies["r"], energies["s"], v, t])
        tl = occupied_transform(session, t, ua, ub, R, S)
        vl = occupied_transform(session, v, ua, ub, R, S)
        if pre_localized_xw:
            xl, wl = direct, crossed
        else:
            xl = occupied_transform(session, direct, ua, ub, R, S)
            wl = occupied_transform(session, crossed, ua, ub, S, R)
        session.launch("reduce_localized_dispersion", reduce_grid, 256,
                       [A, B, R, S, tl, vl, xl, wl, disp, exch])


# ---------------------------------------------------------------------------
# Device-only fragment electrostatics
# ---------------------------------------------------------------------------

def _grid(size):
    return min(65535, (size + 255) // 256)


def diagonal_factors(session, value, *, output=None):
    """Extract C-order (Q,o,o) diagonal factors, preserving native metric gauge."""
    DeviceMath(session).require(value)
    if len(value.shape) != 3 or value.shape[1] != value.shape[2] or min(value.shape) < 1:
        raise ValueError("Positive square occupied DFMO factor blocks required")
    Q, O, _ = value.shape
    if output is None:
        output = session.empty((Q, O))
    else:
        DeviceMath(session).require(output)
        if output.shape != (Q, O) or output.allocation is value.allocation:
            raise ValueError("Wrong or aliased diagonal-factor output")
    session.launch("diagonal_factors", _grid(output.size), 256, [Q, O, value, output])
    return output


def scatter_matrix(session, value, output, row0, col0, *, weight=1):
    """Add a dense device block into native atom/orbital slots on one stream."""
    m = DeviceMath(session)
    m.require(value)
    m.require(output)
    if (len(value.shape) != 2 or len(output.shape) != 2 or min(value.shape) < 1
            or any(type(i) is not int for i in (row0, col0, weight))
            or min(row0, col0) < 0 or abs(weight) > 4
            or row0 + value.shape[0] > output.shape[0]
            or col0 + value.shape[1] > output.shape[1]
            or value.allocation is output.allocation):
        raise ValueError("Invalid fragment block placement/alias/weight")
    session.scatter_add(value, output, row0, col0, weight=float(weight))


def sum_values(session, value):
    """GPU global sum; a subsequent scalar download is reporting, not arithmetic."""
    DeviceMath(session).require(value)
    output = session.empty((1,))
    session.launch("reduce_values", 1, 128, [value.size, value, output])
    return output


def nuclear_matrix(session, xyz, za, zb):
    m = DeviceMath(session)
    for value in (xyz, za, zb):
        m.require(value)
    if (len(xyz.shape) != 2 or xyz.shape[1] != 3 or xyz.shape[0] < 1
            or za.shape != (xyz.shape[0],) or zb.shape != za.shape):
        raise ValueError("Full dimer coordinates/charge vectors required")
    N = xyz.shape[0]
    output = session.empty((N, N))
    session.launch("fragment_nuclear", _grid(N * N), 256, [N, xyz, za, zb, output])
    return output


def electronic_pairs(session, qa, qb, output, natoms):
    """Add 4*(Q|aa).T@(Q|bb) without downloading reusable diagonal factors."""
    m = DeviceMath(session)
    m.require(qa)
    m.require(qb)
    m.require(output)
    if (type(natoms) is not int or natoms < 1
            or len(qa.shape) != 2 or len(qb.shape) != 2
            or qa.shape[0] != qb.shape[0] or min(*qa.shape, *qb.shape) < 1
            or output.shape != (natoms + qa.shape[1] + 1, natoms + qb.shape[1] + 1)):
        raise ValueError("Wrong JKFIT factor/matrix atom-orbital layout")
    with session.scope():
        block = session.gemm_at_b(qa, qb)
        scatter_matrix(session, block, output, natoms, natoms, weight=4)


def nuclear_electronic(session, potential, occupied, output, atom, *, side, natoms):
    """Add 2*diag(L.T V_atom L); native V must include negative nuclear charge."""
    m = DeviceMath(session)
    for value in (potential, occupied, output):
        m.require(value)
    if (side not in ("A", "B") or type(atom) is not int or type(natoms) is not int
            or natoms < 1 or not 0 <= atom < natoms or len(occupied.shape) != 2
            or min(occupied.shape) < 1
            or potential.shape != (occupied.shape[0], occupied.shape[0])
            or len(output.shape) != 2 or min(output.shape) < natoms + 2
            or output.shape[1 if side == "A" else 0] != natoms + occupied.shape[1] + 1):
        raise ValueError("Wrong nuclear/orbital placement or potential layout")
    with session.scope():
        product = session.gemm(potential, occupied)
        diagonal = diagonal_factors(session, session.gemm_at_b(occupied, product).view(
            (1, occupied.shape[1], occupied.shape[1])))
        if side == "A":
            scatter_matrix(session, diagonal, output, atom, natoms, weight=2)
        else:
            scatter_matrix(session, diagonal.view((occupied.shape[1], 1)),
                           output, natoms, atom, weight=2)


def validated_active_atoms(session, za, zb, active_atoms):
    """Optional scheduling metadata, checked against resident charges.

    None preserves the reference all-atom path. Explicit indices must list
    exactly the nonzero charges, including any negative or fractional ones.
    """
    N = za.shape[0]
    if active_atoms is None:
        return (frozenset(range(N)), frozenset(range(N)))
    if (type(active_atoms) is not tuple or len(active_atoms) != 2
            or any(type(indices) is not tuple
                   or any(type(i) is not int or not 0 <= i < N for i in indices)
                   or tuple(sorted(set(indices))) != indices for indices in active_atoms)):
        raise ValueError("Sorted unique bounded atom-index tuples required")
    m = DeviceMath(session)
    m.require(za)
    m.require(zb)
    za_host = session.download(za)
    zb_host = session.download(zb)
    if not (np.isfinite(za_host).all() and np.isfinite(zb_host).all()):
        raise ValueError("Active-atom metadata differs from resident nuclear charges")
    expected = (tuple(np.flatnonzero(za_host != 0.0).tolist()),
                tuple(np.flatnonzero(zb_host != 0.0).tolist()))
    if active_atoms != expected:
        raise ValueError("Active-atom metadata differs from resident nuclear charges")
    return tuple(frozenset(indices) for indices in active_atoms)


@dataclass(frozen=True)
class FragmentElstDevice:
    """Borrowed device outputs, valid only inside the caller's live CUDA scope.

    The original provider identifies the JKFIT plan/metric gauge for subsequent
    fragment induction. Do not download/reupload these factors or substitute a
    separately conditioned plan while consuming this state.
    """
    provider: object
    qa: object
    qb: object
    matrix: object
    total: object
    locc_a: object
    locc_b: object
    work_plan: object = None

    def require_provider(self, provider):
        if provider is not self.provider:
            raise ValueError("Fragment factors require the original JKFIT provider/gauge")
        provider.validate_basis(provider.primary_basis, provider.auxiliary_basis)
        for value in (self.qa, self.qb, self.matrix, self.total, self.locc_a, self.locc_b):
            DeviceMath(provider.session).require(value)
        return self


def felst_device(provider, potential, locc_a, locc_b, xyz, za, zb, *, jkfit_basis, active_atoms=None,
                 external_terms=None):
    """Native JKFIT/point-potential fragment elst, C-assignment, with optional external potentials.

    Caller prepares both native providers OUTSIDE temporary scopes, then owns
    one CUDA scope spanning all fragment terms that reuse the returned factors.
    Localized occupied coefficients, coordinates and charges are raw inputs.
    All numerics, factors, signs, matrix assembly and sums stay on the device.
    No canonical SAPT energy/cache is overwritten here.
    """
    session = provider.session
    if (potential.session is not session or potential.num_charges != 1
            or potential.primary_basis is not provider.primary_basis
            or jkfit_basis is not provider.auxiliary_basis):
        raise ValueError("Explicit shared owned primary/JKFIT plan and one-charge potential required")
    provider.validate_basis(potential.primary_basis, jkfit_basis)
    m = DeviceMath(session)
    for value in (locc_a, locc_b, xyz, za, zb):
        m.require(value)
    if (len(locc_a.shape) != 2 or len(locc_b.shape) != 2
            or locc_a.shape[0] != provider.nao or locc_b.shape[0] != provider.nao
            or min(locc_a.shape[1], locc_b.shape[1]) < 1
            or xyz.shape != (provider.primary_basis.molecule().natom(), 3)
            or za.shape != (xyz.shape[0],) or zb.shape != za.shape):
        raise ValueError("Full-dimer localized occupied/coordinate/charge layouts required")
    N = xyz.shape[0]
    A, B = locc_a.shape[1], locc_b.shape[1]
    Q = provider.naux
    active_a, active_b = validated_active_atoms(session, za, zb, active_atoms)
    potential_calls = 0
    output = session.empty((N + A + 1, N + B + 1), zero=True)
    qa, qb = session.empty((Q, A)), session.empty((Q, B))
    with session.scope():
        avail = _available_device_bytes(session)
        dfmo_budget = min(1024**3, max(64 * 1024**2, avail // 4)) if avail > 0 else 0
        if dfmo_budget == 0 or 8 * Q * (A * A + B * B) <= dfmo_budget:
            factors = provider.compute_device({"aa": (locc_a, locc_a), "bb": (locc_b, locc_b)})
            diagonal_factors(session, factors["aa"], output=qa)
            diagonal_factors(session, factors["bb"], output=qb)
        else:
            # Tile diagonal extraction to bound (Q, blk, blk) DFMO scratch on large systems.
            max_blk = max(1, int(math.isqrt(max(1, dfmo_budget // (8 * Q)))))
            for locc, target_q, count_o in ((locc_a, qa, A), (locc_b, qb, B)):
                for o0 in range(0, count_o, max_blk):
                    blk = min(max_blk, count_o - o0)
                    with session.scope():
                        win = m.window(locc, o0, blk)
                        fac = provider.compute_device({"diag": (win, win)})["diag"]
                        diag_blk = diagonal_factors(session, fac)
                        session.copy_2d(diag_blk, target_q, dst_col=o0)
        scatter_matrix(session, nuclear_matrix(session, xyz, za, zb), output, 0, 0)
        electronic_pairs(session, qa, qb, output, N)
        # cuEST uses positive-test-charge integrals; electrons attract nuclei.
        negative_a = m.combine(za, za, -1, 0)
        negative_b = m.combine(zb, zb, -1, 0)
        for atom in range(N):
            if atom not in active_a and atom not in active_b:
                continue
            with session.scope():
                point = xyz.view((1, 3), offset=24 * atom)
                for side, charge, occupied, active in (
                        ("A", negative_a, locc_b, active_a), ("B", negative_b, locc_a, active_b)):
                    if atom not in active:
                        continue
                    v = potential.compute_device(point, charge.view((1,), offset=8 * atom))
                    potential_calls += 1
                    nuclear_electronic(session, v, occupied, output, atom, side=side, natoms=N)
        if external_terms:
            def _to_dev(val):
                return val if isinstance(val, DeviceArray) else session.upload(np.asarray(val, dtype=np.float64))

            if external_terms.get("extern_a_nuc_b") is not None:
                ea_nb = _to_dev(external_terms["extern_a_nuc_b"]).view((1, N))
                scatter_matrix(session, ea_nb, output, N + A, 0, weight=1)
            if external_terms.get("extern_b_nuc_a") is not None:
                eb_na = _to_dev(external_terms["extern_b_nuc_a"]).view((N, 1))
                scatter_matrix(session, eb_na, output, 0, N + B, weight=1)
            if external_terms.get("VA_extern") is not None:
                with session.scope():
                    va_ext = _to_dev(external_terms["VA_extern"])
                    vbb = session.gemm_at_b(locc_b, session.gemm(va_ext, locc_b))
                    diag_b = diagonal_factors(session, vbb.view((1, B, B)))
                    scatter_matrix(session, diag_b, output, N + A, N, weight=2)
            if external_terms.get("VB_extern") is not None:
                with session.scope():
                    vb_ext = _to_dev(external_terms["VB_extern"])
                    vaa = session.gemm_at_b(locc_a, session.gemm(vb_ext, locc_a))
                    diag_a = diagonal_factors(session, vaa.view((1, A, A)))
                    scatter_matrix(session, diag_a.view((A, 1)), output, N, N + B, weight=2)
            ext_ie = float(external_terms.get("extern_extern_IE", 0.0))
            if ext_ie != 0.0:
                ext_val = session.upload(np.array([[ext_ie]], dtype=np.float64))
                scatter_matrix(session, ext_val, output, N + A, N + B, weight=1)
    return FragmentElstDevice(
        provider, qa, qb, output, sum_values(session, output), locc_a, locc_b,
        {"point_potential_calls": potential_calls, "zero_charge_calls_skipped": 2 * N - potential_calls,
         "charge_activity_validation": "device-verified" if active_atoms is not None else "all-atom-reference"})


# ---------------------------------------------------------------------------
# Unscaled localized first-order S^2 exchange
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class FragmentExchangeDevice:
    matrix: object
    total: object


def fexch_device(elst_state, locc_a, locc_b, vir_a, vir_b, matrices, *, natoms):
    """Return native atom/occupied slots and GPU sum, without host intermediates.

    The live electrostatic state identifies the original shared JKFIT provider,
    metric gauge and lifetime. No new SCF/JK engine or CPU factor cache is made.
    Every input matrix is already on this CUDA session. The caller owns the
    enclosing scope, including this result and elst_state's reusable factors.
    """
    provider = elst_state.provider
    elst_state.require_provider(provider)
    session = provider.session
    m = DeviceMath(session)
    if set(matrices) != {"S", "V_A", "J_A", "V_B", "J_B"}:
        raise ValueError("Raw shared upstream S/V/J matrices required")
    for value in (locc_a, locc_b, vir_a, vir_b, *matrices.values()):
        m.require(value)
    if (type(natoms) is not int or natoms < 1
            or any(v.shape != (provider.nao, provider.nao) for v in matrices.values())
            or any(len(v.shape) != 2 or v.shape[0] != provider.nao or v.shape[1] < 1
                   for v in (locc_a, locc_b, vir_a, vir_b))):
        raise ValueError("Positive common-AO exchange orbital/matrix layouts required")
    A, B = locc_a.shape[1], locc_b.shape[1]
    if elst_state.matrix.shape != (natoms + A + 1, natoms + B + 1):
        raise ValueError("Exchange must preserve shared atom/all-occupied slots")
    output = session.empty((natoms + A + 1, natoms + B + 1), zero=True)
    with session.scope():
        S = matrices["S"]
        wa = m.combine(matrices["V_A"], matrices["J_A"], 1, 2)
        wb = m.combine(matrices["V_B"], matrices["J_B"], 1, 2)
        sab = session.gemm_at_b(locc_a, session.gemm(S, locc_b))
        sba = session.gemm_at_b(locc_b, session.gemm(S, locc_a))
        sas = session.gemm_at_b(locc_a, session.gemm(S, vir_b))
        sbr = session.gemm_at_b(locc_b, session.gemm(S, vir_a))
        # Linearity moves virtual contractions to device coefficient spaces,
        # avoiding host disk Bab/Bba tensors and Q*occupied*virtual storage.
        ta = session.gemm(vir_a, m.window(sbr, transpose=True))
        tb = session.gemm(vir_b, m.window(sas, transpose=True))
        wbab = session.gemm_at_b(locc_a, session.gemm(wb, ta))
        waba = session.gemm_at_b(locc_b, session.gemm(wa, tb))
        Q = provider.naux
        avail = _available_device_bytes(session)
        exch_budget = min(1024**3, max(64 * 1024**2, avail // 3)) if avail > 0 else 0
        if exch_budget == 0 or 8 * Q * 2 * A * B <= exch_budget:
            factors = provider.compute_device({"Bab": (locc_a, ta), "Bba": (locc_b, tb)})
            if (factors["Bab"].shape != (Q, A, B)
                    or factors["Bba"].shape != (Q, B, A)):
                raise ValueError("Native exchange DFMO factor layout differs")
            for value in factors.values():
                m.require(value)
            pairs = session.empty((A, B))
            session.launch("reduce_fragment_exchange", min(65535, A * B), 128,
                           [Q, A, B, sab, sba, wbab, waba, factors["Bab"], factors["Bba"], pairs])
            scatter_matrix(session, pairs, output, natoms, natoms)
        else:
            # Tile localized occupied pairs so (Q, A_blk, B_blk) stays within VRAM.
            max_prod = max(1, exch_budget // (16 * Q))
            a_blk = min(A, max(1, int(math.isqrt(max_prod))))
            b_blk = min(B, max(1, max_prod // a_blk))
            for a0 in range(0, A, a_blk):
                na_t = min(a_blk, A - a0)
                for b0 in range(0, B, b_blk):
                    nb_t = min(b_blk, B - b0)
                    with session.scope():
                        la_t = m.window(locc_a, a0, na_t)
                        ta_t = m.window(ta, b0, nb_t)
                        lb_t = m.window(locc_b, b0, nb_t)
                        tb_t = m.window(tb, a0, na_t)
                        fac = provider.compute_device({"Bab": (la_t, ta_t), "Bba": (lb_t, tb_t)})
                        sab_t = session.empty((na_t, nb_t))
                        wbab_t = session.empty((na_t, nb_t))
                        sba_t = session.empty((nb_t, na_t))
                        waba_t = session.empty((nb_t, na_t))
                        session.copy_2d(sab.view((na_t, B), offset=8 * a0 * B), sab_t, src_col=b0, cols=nb_t)
                        session.copy_2d(wbab.view((na_t, B), offset=8 * a0 * B), wbab_t, src_col=b0, cols=nb_t)
                        session.copy_2d(sba.view((nb_t, A), offset=8 * b0 * A), sba_t, src_col=a0, cols=na_t)
                        session.copy_2d(waba.view((nb_t, A), offset=8 * b0 * A), waba_t, src_col=a0, cols=na_t)
                        pairs_t = session.empty((na_t, nb_t))
                        session.launch("reduce_fragment_exchange", min(65535, na_t * nb_t), 128,
                                       [Q, na_t, nb_t, sab_t, sba_t, wbab_t, waba_t, fac["Bab"], fac["Bba"], pairs_t])
                        scatter_matrix(session, pairs_t, output, natoms + a0, natoms + b0)
    return FragmentExchangeDevice(output, sum_values(session, output))


# ---------------------------------------------------------------------------
# Memory-budgeted resident singlet HF response (PCG)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ResponseSolution:
    amplitudes: object
    iterations: int
    absolute_residual: float
    relative_residual: float


class HFResponseOperator:
    """Full occupied response; frozen-core removal is deliberately unsupported.

    H+ X = gap*X + 4 J[X] - K[X] - K[X]^T. Native same-gauge (ov,oo,vv)
    DFMO factors replace AO JK calls. PCG solves H+Y=W and returns physical x=-Y.
    Retains the same-gauge native factors and uses Q-blocked FP64 GEMMs for
    both exchange terms. Admission is by explicit resident/workspace budgets,
    not a small-system P² work cap. Oversized memory fails before native DFMO.
    """

    def __init__(self, provider, occupied, virtual, energies, *,
                 max_workspace_bytes=256 * 1024**2, max_factor_bytes=None,
                 max_exchange_products=None, vv_free=None):
        self.provider, self.session = provider, provider.session
        m = DeviceMath(self.session)
        if set(energies) != {"o", "v"}:
            raise ValueError("Full canonical occupied/virtual energies required")
        for value in (occupied, virtual, *energies.values()):
            m.require(value)
        if (len(occupied.shape) != 2 or len(virtual.shape) != 2
                or occupied.shape[0] != provider.nao or virtual.shape[0] != provider.nao
                or energies["o"].shape != (occupied.shape[1],) or energies["v"].shape != (virtual.shape[1],)):
            raise ValueError("Canonical full-occupied/virtual response layouts required")
        self.O, self.V = occupied.shape[1], virtual.shape[1]
        self.Q = provider.naux
        self.P = self.O * self.V
        if min(self.Q, self.O, self.V) < 1 or max(self.Q, self.O, self.V, self.P) > 2**31 - 1:
            raise ValueError("Response dimensions exceed the native GEMM ABI")
        # An explicit legacy work ceiling remains a caller opt-in, never a
        # hidden admission policy for the scalable implementation.
        if max_exchange_products is not None:
            if (type(max_exchange_products) is not int or max_exchange_products < 1
                    or self.Q * self.P * self.P > max_exchange_products):
                raise ValueError("Response exceeds explicit exchange work admission")
        if type(max_workspace_bytes) is not int or max_workspace_bytes < 1:
            raise ValueError("Response workspace admission needs a positive byte budget")
        fixed = 8 * (2 * self.P + self.Q)  # Coulomb, exchange accumulator and density.
        per_q = 8 * (3 * self.P + self.O * self.O)  # T1, K1, T2 and K2 batched outputs.
        if max_workspace_bytes < fixed + per_q:
            raise ValueError("Response workspace admission cannot fit one Q block")
        self.q_batch = min(self.Q, (max_workspace_bytes - fixed) // per_q)
        self.factor_bytes = 8 * self.Q * (self.P + self.O * self.O + self.V * self.V)
        workspace = fixed + self.q_batch * per_q
        reserve = workspace + 8 * (32 * self.P + 3 * provider.nao * (self.O + self.V))
        if max_factor_bytes is not None and (
                type(max_factor_bytes) is not int or max_factor_bytes < 1
                or self.factor_bytes > max_factor_bytes):
            raise ValueError("Response resident-factor admission exceeds byte budget")
        avail = _available_device_bytes(self.session)
        self._occupied, self._virtual = occupied, virtual
        # Fall back automatically to VV-free mode when (Q, V, V) would exceed single-GPU VRAM.
        if vv_free is not None:
            use_vv_free = bool(vv_free)
        else:
            use_vv_free = (max_factor_bytes is None and avail > 0
                           and self.factor_bytes + reserve > int(0.80 * avail))
        self.vv_free = use_vv_free
        if use_vv_free:
            self.factor_bytes = 8 * self.Q * (self.P + self.O * self.O)
            self.v_slab = min(
                self.V,
                max(1, (max(32 * 1024**2, avail // 5)) // max(1, 8 * self.Q * self.O)),
            )
            self.session.check_memory(self.factor_bytes + workspace)
            self.work_plan = {"algorithm": "native-fp64-vv-free-Q-blocked",
                              "resident_factor_bytes": self.factor_bytes, "workspace_bytes": workspace,
                              "q_batch": self.q_batch, "v_slab": self.v_slab,
                              "reserved_total_bytes": self.factor_bytes + workspace}
        else:
            self.v_slab = self.V
            self.session.check_memory(self.factor_bytes + reserve)
            self.work_plan = {"algorithm": "native-fp64-Q-blocked-strided-batched",
                              "resident_factor_bytes": self.factor_bytes, "workspace_bytes": workspace,
                              "q_batch": self.q_batch, "reserved_total_bytes": self.factor_bytes + reserve,
                              "workspace_policy": "one-apply-stream-ordered-reuse",
                              "per_q_batch_allocations": 0, "per_q_batch_cleanup_scopes": 0}
        self.energies = dict(energies)
        provider.validate_basis(provider.primary_basis, provider.auxiliary_basis)
        eo_host = self.session.download(energies["o"])
        ev_host = self.session.download(energies["v"])
        if (not np.isfinite(eo_host).all() or not np.isfinite(ev_host).all()
                or float(np.max(np.abs(eo_host))) >= 1e300
                or float(np.max(np.abs(ev_host))) >= 1e300
                or float(np.max(eo_host)) >= float(np.min(ev_host))):
            raise ValueError("Response requires finite positive orbital gaps")
        if use_vv_free:
            self.factors = provider.compute_device({"ov": (occupied, virtual), "oo": (occupied, occupied)})
            expected_shapes = (("ov", (self.Q, self.O, self.V)), ("oo", (self.Q, self.O, self.O)))
        else:
            self.factors = provider.compute_device({"ov": (occupied, virtual), "oo": (occupied, occupied),
                                                    "vv": (virtual, virtual)})
            expected_shapes = (("ov", (self.Q, self.O, self.V)), ("oo", (self.Q, self.O, self.O)),
                               ("vv", (self.Q, self.V, self.V)))
        for name, shape in expected_shapes:
            m.require(self.factors[name])
            if self.factors[name].shape != shape:
                raise ValueError("Native response factor layout differs")

    def _require(self, trial):
        if self.provider.closed or self.provider.failed:
            raise RuntimeError("Response factors require the original live native provider")
        m = DeviceMath(self.session)
        m.require(trial)
        for value in (*self.factors.values(), *self.energies.values()):
            m.require(value)
        if trial.shape != (self.O, self.V):
            raise ValueError("Wrong canonical occupied-virtual response vector")

    def apply(self, trial):
        self._require(trial)
        session = self.session
        output = session.empty(trial.shape)
        with session.scope():
            flat = self.factors["ov"].view((self.Q, self.P))
            density = session.gemm(flat, trial.view((self.P, 1)))
            coulomb = session.gemm_at_b(flat, density).view(trial.shape)
            exchange = session.empty(trial.shape, zero=True)
            # One bounded workspace per apply, not four allocations and a
            # device-wide cleanup synchronization for every Q slab. All GEMMs
            # and accumulation kernels use the same stream: the next slab can
            # overwrite these buffers only after the preceding accumulation.
            # Keep them inside this scope (not on the operator) so independent
            # applies/sources cannot retain scratch or overwrite each other's
            # returned vectors. No native provider work borrows this workspace.
            if self.vv_free:
                m = DeviceMath(session)
                # K2_ia = sum_Qjb OV_Qib X_jb OV_Qja
                t2 = session.empty((self.q_batch, self.O, self.O))
                k2 = session.empty((self.q_batch, self.O, self.V))
                ones = session.upload(np.ones((1, self.q_batch), dtype=np.float64))
                for start in range(0, self.Q, self.q_batch):
                    count = min(self.q_batch, self.Q - start)
                    ov = self.factors["ov"].view((count, self.O, self.V), offset=8 * start * self.P)
                    second = t2.view((count, self.O, self.O))
                    second_exchange = k2.view((count, self.O, self.V))
                    session.gemm_batched(ov, trial, transpose_right=True, out=second)
                    session.gemm_batched(second, ov, out=second_exchange)
                    summed = session.gemm(ones.view((1, count)), second_exchange.view((count, self.P))).view((self.O, self.V))
                    scatter_matrix(session, summed, exchange, 0, 0, weight=1)
                # K1_ia = sum_Qj OO_Qij * (C_vir^T B^Q (C_vir X^T))_aj without storing (Q, V, V).
                right_ao = session.gemm(self._virtual, trial, transpose_right=True)
                for v0 in range(0, self.V, self.v_slab):
                    vc = min(self.v_slab, self.V - v0)
                    with session.scope():
                        v_win = m.window(self._virtual, v0, vc)
                        f_vr = self.provider.compute_device({"vr": (v_win, right_ao)})["vr"]
                        k1_slab = session.empty((self.q_batch, self.O, vc))
                        for start in range(0, self.Q, self.q_batch):
                            count = min(self.q_batch, self.Q - start)
                            oo = self.factors["oo"].view((count, self.O, self.O), offset=8 * start * self.O * self.O)
                            vr = f_vr.view((count, vc, self.O), offset=8 * start * vc * self.O)
                            k1 = k1_slab.view((count, self.O, vc))
                            session.gemm_batched(oo, vr, transpose_right=True, out=k1)
                            summed = session.gemm(ones.view((1, count)), k1.view((count, self.O * vc))).view((self.O, vc))
                            scatter_matrix(session, summed, exchange, 0, v0, weight=1)
            else:
                t1 = session.empty((self.q_batch, self.O, self.V))
                k1 = session.empty((self.q_batch, self.O, self.V))
                t2 = session.empty((self.q_batch, self.O, self.O))
                k2 = session.empty((self.q_batch, self.O, self.V))
                for start in range(0, self.Q, self.q_batch):
                    count = min(self.q_batch, self.Q - start)

                    def slab(name, left, right):
                        return self.factors[name].view((count, left, right),
                                                       offset=8 * start * left * right)

                    ov = slab("ov", self.O, self.V)
                    oo = slab("oo", self.O, self.O)
                    vv = slab("vv", self.V, self.V)
                    first = t1.view((count, self.O, self.V))
                    first_exchange = k1.view((count, self.O, self.V))
                    second = t2.view((count, self.O, self.O))
                    second_exchange = k2.view((count, self.O, self.V))
                    # K1_ia = sum_Qjb OO_Qij X_jb VV_Qab.
                    session.gemm_batched(oo, trial, out=first)
                    session.gemm_batched(first, vv, transpose_right=True, out=first_exchange)
                    # K2_ia = sum_Qjb OV_Qib X_jb OV_Qja, NOT K1.T.
                    session.gemm_batched(ov, trial, transpose_right=True, out=second)
                    session.gemm_batched(second, ov, out=second_exchange)
                    session.launch("response_accumulate_exchange",
                                   min(65535, (self.P + 255) // 256), 256,
                                   [count, self.P, first_exchange, second_exchange, exchange])
            session.launch("response_finish", min(65535, (self.P + 255) // 256), 256,
                           [self.O, self.V, self.energies["o"], self.energies["v"],
                            trial, coulomb, exchange, output])
        return output

    def solve(self, rhs, *, rtol=1e-10, atol=1e-12, max_iterations=128):
        """Resident PCG with scalar-only host control and a true-residual check.

        Nonpositive curvature, nonfinite values and nonconvergence fail closed.
        There is no CPU dense/JK solver fallback and no source execution retry.
        """
        self._require(rhs)
        if (type(max_iterations) is not int or not 1 <= max_iterations <= 4096
                or any(type(v) not in (float, int) or not np.isfinite(v) or v < 0 for v in (rtol, atol))
                or max(rtol, atol) == 0):
            raise ValueError("Finite nonnegative tolerances/positive iteration limit required")
        session = self.session
        m = DeviceMath(session)
        grid = min(65535, (self.P + 255) // 256)
        output = session.empty(rhs.shape, zero=True)
        with session.scope():
            solution = session.empty(rhs.shape, zero=True)
            residual = session.copy_d2d(rhs, session.empty(rhs.shape))
            z = session.empty(rhs.shape)
            direction = session.empty(rhs.shape)
            b2 = session.dot(rhs, rhs)

            def metrics(r2_val):
                if (not math.isfinite(r2_val) or not math.isfinite(b2)
                        or r2_val < 0.0 or b2 < 0.0):
                    raise RuntimeError("Nonfinite HF response residual")
                r = math.sqrt(r2_val)
                b = math.sqrt(b2)
                threshold = max(float(atol), float(rtol) * b)
                rel = r / b if b > 0.0 else r
                if not (math.isfinite(r) and math.isfinite(rel)):
                    raise RuntimeError("Nonfinite HF response residual")
                return r, rel, bool(r <= threshold)

            def precondition():
                session.launch("response_precondition", grid, 256,
                               [self.O, self.V, self.energies["o"], self.energies["v"], residual, z])

            absolute, relative, converged = metrics(session.dot(residual, residual))
            if converged:
                return ResponseSolution(output, 0, absolute, relative)
            precondition()
            rho = session.dot(residual, z)
            if not math.isfinite(rho):
                raise RuntimeError("Nonfinite HF response residual")
            session.copy_d2d(z, direction)
            for iteration in range(1, max_iterations + 1):
                with session.scope():
                    product = self.apply(direction)
                    curvature = session.dot(direction, product)
                    if not math.isfinite(curvature) or curvature <= 0.0:
                        raise RuntimeError("HF response has nonpositive/nonfinite curvature")
                    alpha = rho / curvature
                    if not math.isfinite(alpha):
                        raise RuntimeError("Nonfinite HF response residual")
                    session.axpy(direction, solution, alpha=alpha)
                    session.axpy(product, residual, alpha=-alpha)
                    absolute, relative, converged = metrics(session.dot(residual, residual))
                    if converged:
                        # Recurrence convergence is not sufficient: verify the
                        # actual residual of the positive physical operator.
                        true_residual = m.combine(rhs, self.apply(solution), 1, -1)
                        absolute, relative, converged = metrics(session.dot(true_residual, true_residual))
                        if not converged:
                            raise RuntimeError("HF response true residual exceeds tolerance")
                        session.geam(solution, solution, alpha=-1.0, beta=0.0, out=output)
                        return ResponseSolution(output, iteration, absolute, relative)
                    precondition()
                    rho_new = session.dot(residual, z)
                    if not math.isfinite(rho_new) or rho == 0.0:
                        raise RuntimeError("Nonfinite HF response residual")
                    beta = rho_new / rho
                    if not math.isfinite(beta):
                        raise RuntimeError("Nonfinite HF response residual")
                    session.geam(z, direction, alpha=1.0, beta=beta, out=direction)
                    rho = rho_new
            raise RuntimeError("HF response did not converge within its iteration limit")


# ---------------------------------------------------------------------------
# Uncoupled and coupled directional fragment induction
# ---------------------------------------------------------------------------

def projected_coulomb(session, density_factors, target_factors):
    """J[generalized density] in a target MO block, using ONE shared DFMO gauge.

    Inputs are already metric-transformed native factors (Q,k,k) and (Q,o,v).
    Trace over occupied density columns, then contract Q; no AO J matrix, CPU
    factor, spin factor, or second whitening operation is introduced.
    """
    m = DeviceMath(session)
    for value in (density_factors, target_factors):
        m.require(value)
    if (len(density_factors.shape) != 3 or len(target_factors.shape) != 3
            or density_factors.shape[1] != density_factors.shape[2]
            or density_factors.shape[0] != target_factors.shape[0]):
        raise ValueError("Shared-Q square density and occupied-virtual factors required")
    Q, O, _ = density_factors.shape
    rho = session.empty((Q, 1))
    session.launch("trace_factors", min(65535, Q), 128, [Q, O, density_factors, rho])
    _, A, V = target_factors.shape
    result = session.gemm_at_b(rho, target_factors.view((Q, A * V)))
    return result.view((A, V))


def exchange_induction_target(session, matrices, localized, virtual, jp, *, side):
    """Localized S^2 exchange-induction target; JP is already projected to MO.

    Raw upstream AO matrices remain resident; generalized J_P is obtained by
    projected_coulomb() from the same original JKFIT plan. Mixed K_O is not
    symmetric: swap A/B AND transpose it for the B-response direction.
    """
    fields = {"S", "D_A", "D_B", "V_A", "V_B", "J_A", "J_B", "K_A", "K_B", "J_O", "K_O"}
    if side not in ("A", "B") or set(matrices) != fields:
        raise ValueError("Complete raw shared exchange-induction AO inputs required")
    m = DeviceMath(session)
    for value in (*matrices.values(), localized, virtual, jp):
        m.require(value)
    if (len(localized.shape) != 2 or len(virtual.shape) != 2
            or localized.shape[0] != virtual.shape[0]
            or jp.shape != (localized.shape[1], virtual.shape[1])
            or any(value.shape != (localized.shape[0], localized.shape[0]) for value in matrices.values())):
        raise ValueError("Common AO and projected-JP target layouts required")
    other = "B" if side == "A" else "A"
    S = matrices["S"]
    da, db = matrices["D_" + side], matrices["D_" + other]
    ka, kb = matrices["K_" + side], matrices["K_" + other]
    wa = m.combine(matrices["V_" + side], matrices["J_" + side], 1, 2)
    wb = m.combine(matrices["V_" + other], matrices["J_" + other], 1, 2)
    ko = matrices["K_O"] if side == "A" else m.window(matrices["K_O"], transpose=True)
    ha, hb = m.combine(wa, ka, 1, -1), m.combine(wb, kb, 1, -1)
    left = m.terms((-1, ha), (1, m.product(S, da, wb)), (1, m.product(wa, db, S)),
                   (-1, m.window(ko, transpose=True)))
    right = m.terms((-1, hb), (1, m.product(wb, da, S)), (-1, ko))
    operator = m.terms((-1, kb), (-2, matrices["J_O"]), (1, ko),
                       (1, m.product(S, db, left)), (1, m.product(right, db, S)))
    base = session.gemm_at_b(localized, session.gemm(operator, virtual))
    return m.combine(base, jp, 1, 2)


def uncoupled_source(session, source, energies, rotation, targets, outputs, *, column):
    """Divide a canonical source, localize amplitudes, reduce one source column.

    Caller validates full occupied rotation/gaps once before its source loop.
    `source` is canonical (occ,vir); localized `targets['ind']` is wL and
    optional `targets['exch']` is uL. Occupied space includes frozen orbitals.
    `outputs` has corresponding (localizedOcc,sourceCount) device matrices.
    No download or host arithmetic occurs. All returned effects are borrowed
    writes into caller-owned outputs; temporary amplitudes are scope bounded.
    """
    if (set(energies) != {"o", "v"} or set(targets) not in ({"ind"}, {"ind", "exch"})
            or set(outputs) != set(targets) or type(column) is not int or column < 0):
        raise ValueError("Canonical energies and matching directional components required")
    m = DeviceMath(session)
    inputs = (source, rotation, *energies.values(), *targets.values())
    for value in (*inputs, *outputs.values()):
        m.require(value)
    if len(source.shape) != 2:
        raise ValueError("A canonical occupied-virtual source matrix is required")
    O, V = source.shape
    shape = outputs["ind"].shape
    if (rotation.shape != (O, O) or energies["o"].shape != (O,) or energies["v"].shape != (V,)
            or any(value.shape != (O, V) for value in targets.values())
            or len(shape) != 2 or shape[0] != O or column >= shape[1]
            or any(value.shape != shape for value in outputs.values())
            or any(value.allocation is output.allocation for value in inputs for output in outputs.values())
            or ("exch" in outputs and outputs["ind"].allocation is outputs["exch"].allocation)):
        raise ValueError("Wrong directional induction layout/placement/alias")
    with session.scope():
        canonical = session.empty(source.shape)
        session.launch("make_single_amplitudes", min(65535, (source.size + 255) // 256), 256,
                       [O, V, source, energies["o"], energies["v"], canonical])
        localized = session.gemm_at_b(rotation, canonical)
        session.launch("reduce_induction_source", min(65535, O), 128,
                       [O, V, shape[1], column, localized, targets["ind"], targets.get("exch"),
                        outputs["ind"], outputs.get("exch")])


def occupied_rotation(session, canonical, localized, overlap, occupied_energy, virtual_energy):
    """Extract and validate the full occupied rotation on GPU, including frozen.

    Only scalar consistency/gap errors are downloaded; no orbital matrix is
    staged. The caller separately checks the returned rotations' orthogonality.
    """
    m = DeviceMath(session)
    for value in (canonical, localized, overlap, occupied_energy, virtual_energy):
        m.require(value)
    if (len(canonical.shape) != 2 or canonical.shape != localized.shape
            or overlap.shape != (canonical.shape[0], canonical.shape[0])
            or occupied_energy.shape != (canonical.shape[1],) or len(virtual_energy.shape) != 1):
        raise ValueError("Full occupied/overlap/energy layouts required")
    rotation = session.empty((canonical.shape[1], canonical.shape[1]))
    with session.scope():
        session.gemm_at_b(canonical, session.gemm(overlap, localized), out=rotation)
        residual = m.combine(session.gemm(canonical, rotation), localized, 1, -1)
        error = session.empty((1,))
        session.launch("matrix_error", 1, 128, [residual.size, residual, error])
        worst = float(session.download(error)[0])
        if not np.isfinite(worst) or worst > 1e-10:
            raise ValueError("Localized occupied orbitals are outside the canonical occupied span")
        eo_host = session.download(occupied_energy)
        ev_host = session.download(virtual_energy)
        if (not np.isfinite(eo_host).all() or not np.isfinite(ev_host).all()
                or float(np.max(np.abs(eo_host))) >= 1e300
                or float(np.max(np.abs(ev_host))) >= 1e300
                or float(np.max(eo_host)) >= float(np.min(ev_host))):
            raise ValueError("Induction requires finite strictly positive occupied-virtual gaps")
    return rotation


@dataclass(frozen=True)
class Ind20uDevice:
    """Two directional component matrices and device scalar sums."""
    ab: object
    ba: object
    total_ab: object
    total_ba: object


@dataclass(frozen=True)
class Find20uDevice:
    ind20u: object
    exch_ind20u: object
    combined_ab: object
    combined_ba: object
    total_ab: object
    total_ba: object


@dataclass(frozen=True)
class CoupledComponentsDevice:
    induction: object
    exchange_induction: object
    combined_ab: object
    combined_ba: object
    total_ab: object
    total_ba: object


@dataclass(frozen=True)
class CoupledFindDevice:
    uncoupled: object
    coupled: object
    response_diagnostics: tuple


def ind20u_device(elst_state, potential, occupied, virtuals, energies, matrices, xyz, za, zb, *,
                  external_terms=None):
    """Native nuclear/electronic/external sources and device uncoupled Ind20u directions."""
    return _directional_device(elst_state, potential, occupied, virtuals, energies, matrices, xyz, za, zb,
                               exchange=False, external_terms=external_terms)


def find20u_device(elst_state, potential, occupied, virtuals, energies, matrices, xyz, za, zb, *,
                   external_terms=None):
    """Unscaled uncoupled Ind20u AND Exch-Ind20u, same native JKFIT gauge."""
    return _directional_device(elst_state, potential, occupied, virtuals, energies, matrices, xyz, za, zb,
                               exchange=True, external_terms=external_terms)


def coupled_find_device(elst_state, potential, occupied, virtuals, energies, matrices, xyz, za, zb, *,
                        response_rtol=1e-10, response_atol=1e-12, response_max_iterations=128,
                        external_terms=None, monomer_wfns=None):
    """Resident HF intramonomer response, preserving uncoupled matrices too.

    Each nuclear/electronic/external source is constructed once, then used by
    both the uncoupled denominator path and the positive-Hessian CG solve.
    When ``monomer_wfns`` with attached ``cuESTJK`` builders are provided, solves
    sources in GPU-batched tiles via ``CUEST_DEVICE_CG`` without allocating
    O(Q * V^2) response factors.
    """
    return _directional_device(
        elst_state, potential, occupied, virtuals, energies, matrices, xyz, za, zb,
        exchange=True,
        response_options={"rtol": response_rtol, "atol": response_atol,
                          "max_iterations": response_max_iterations},
        external_terms=external_terms, monomer_wfns=monomer_wfns)


def _directional_device(elst_state, potential, occupied, virtuals, energies, matrices, xyz, za, zb, *,
                        exchange, response_options=None, external_terms=None, monomer_wfns=None):
    provider = elst_state.provider
    elst_state.require_provider(provider)
    session = provider.session
    m = DeviceMath(session)
    if (potential.session is not session or potential.num_charges != 1
            or potential.primary_basis is not provider.primary_basis):
        raise ValueError("Induction requires the original owned primary/JKFIT potential context")
    fields = {"S", "V_A", "J_A", "V_B", "J_B"}
    if exchange:
        fields |= {"D_A", "D_B", "K_A", "K_B", "J_O", "K_O"}
    if (set(occupied) != {"A", "B"} or set(virtuals) != {"A", "B"}
            or set(energies) != set("arbs") or set(matrices) != fields):
        raise ValueError("Raw shared HF induction inputs required")
    for value in (*occupied.values(), *virtuals.values(), *energies.values(), *matrices.values(), xyz, za, zb):
        m.require(value)
    N = provider.primary_basis.molecule().natom()
    local = {"A": elst_state.locc_a, "B": elst_state.locc_b}
    for side, o, v in (("A", "a", "r"), ("B", "b", "s")):
        if (occupied[side].shape != local[side].shape or occupied[side].shape[0] != provider.nao
                or len(virtuals[side].shape) != 2 or virtuals[side].shape[0] != provider.nao
                or energies[o].shape != (occupied[side].shape[1],)
                or energies[v].shape != (virtuals[side].shape[1],)):
            raise ValueError("Wrong full-occupied/canonical virtual/energy layouts")
    A, B = local["A"].shape[1], local["B"].shape[1]
    Q = provider.naux
    shape = (N + A + 1, N + B + 1)
    if (elst_state.matrix.shape != shape or elst_state.qa.shape != (Q, A)
            or elst_state.qb.shape != (Q, B) or xyz.shape != (N, 3)
            or za.shape != (N,) or zb.shape != (N,)
            or any(value.shape != (provider.nao, provider.nao) for value in matrices.values())):
        raise ValueError("Wrong atom/source/shared-JKFIT layout")
    ab, ba = session.empty(shape, zero=True), session.empty(shape, zero=True)
    xab, xba = (session.empty(shape, zero=True), session.empty(shape, zero=True)) if exchange else (None, None)
    coupled = response_options is not None
    if coupled:
        cab, cba, cxab, cxba = (session.empty(shape, zero=True) for _ in range(4))
    diagnostics = []
    # Identify active (nonzero-charge) atoms of each monomer once so zero-charge
    # ghost/other-fragment slots skip point potentials and response solves.
    za_host = session.download(za)
    zb_host = session.download(zb)
    active_atoms_map = {
        "A": tuple(int(i) for i in np.flatnonzero(za_host != 0.0)),
        "B": tuple(int(i) for i in np.flatnonzero(zb_host != 0.0)),
    }
    with session.scope():
        rotations = {side: occupied_rotation(session, occupied[side], local[side], matrices["S"],
                     energies[o], energies[v]) for side, o, v in (("A", "a", "r"), ("B", "b", "s"))}
        validate_rotations(session, rotations["A"], rotations["B"])

        # Compute only the 1D (Q, 1) generalized-density trace vectors rho_A, rho_B
        # sequentially and discard the (Q, O, O) DFMO factors immediately.
        rho_vecs = {}
        if exchange:
            avail_rho = _available_device_bytes(session)
            rho_budget = min(512 * 1024**2, max(32 * 1024**2, avail_rho // 4)) if avail_rho > 0 else 0
            for side, other in (("A", "B"), ("B", "A")):
                O_s = occupied[side].shape[1]
                rho_out = session.empty((Q, 1), zero=True)
                with session.scope():
                    prime = m.product(matrices["D_" + side], matrices["S"],
                                      matrices["D_" + other], matrices["S"], occupied[side])
                    if rho_budget == 0 or 8 * Q * O_s * O_s <= rho_budget:
                        fac = provider.compute_device({"rho": (prime, occupied[side])})["rho"]
                        session.launch("trace_factors", min(65535, Q), 128, [Q, O_s, fac, rho_out])
                    else:
                        o_blk = max(1, int(math.isqrt(max(1, rho_budget // (8 * Q)))))
                        tmp_rho = session.empty((Q, 1))
                        for o0 in range(0, O_s, o_blk):
                            oc = min(o_blk, O_s - o0)
                            with session.scope():
                                fac = provider.compute_device({
                                    "rho": (m.window(prime, o0, oc), m.window(occupied[side], o0, oc))
                                })["rho"]
                                session.launch("trace_factors", min(65535, Q), 128, [Q, oc, fac, tmp_rho])
                                session.axpy(tmp_rho, rho_out, alpha=1.0)
                rho_vecs[side] = rho_out

        # Process one monomer side at a time in its own scope with V-tiled DFMO.
        for side, other, diagonal, charges, target_output in (
                ("A", "B", elst_state.qb, zb, ab), ("B", "A", elst_state.qa, za, ba)):
            O, V = occupied[side].shape[1], virtuals[side].shape[1]
            K_other = local[other].shape[1]
            C = N + K_other + 1
            o, v = ("a", "r") if side == "A" else ("b", "s")
            with session.scope():
                avail = _available_device_bytes(session)
                dfmo_budget = min(512 * 1024**2, max(32 * 1024**2, avail // 4)) if avail > 0 else 0
                v_blk = V if dfmo_budget == 0 else min(V, max(1, dfmo_budget // max(1, 8 * Q * O)))
                src_budget = min(512 * 1024**2, max(32 * 1024**2, avail // 4)) if avail > 0 else 0
                k_blk = K_other if src_budget == 0 else min(K_other, max(1, src_budget // max(1, 8 * O * V)))

                # Build jp_occ (and all electronic sources if k_blk == K_other) via V-tiled DFMO.
                # Eliminates separate target_A/target_B DFMO calls via jp_locc = U^T @ jp_occ.
                jp_occ = session.empty((O, V)) if exchange else None
                precomputed_sources = None
                if k_blk == K_other:
                    precomputed_sources = session.empty((K_other, O, V))
                for v0 in range(0, V, v_blk):
                    vc = min(v_blk, V - v0)
                    with session.scope():
                        v_win = virtuals[side] if (v0 == 0 and vc == V) else m.window(virtuals[side], v0, vc)
                        block = provider.compute_device({"ov": (occupied[side], v_win)})["ov"]
                        if block.shape != (Q, O, vc):
                            raise ValueError("Native induction source DFMO layout differs")
                        flat = block.view((Q, O * vc))
                        if exchange:
                            jp_slab = session.gemm_at_b(rho_vecs[other], flat).view((O, vc))
                            session.copy_2d(jp_slab, jp_occ, dst_col=v0)
                        if precomputed_sources is not None:
                            src_slab = session.gemm_at_b(diagonal, flat)
                            src_slab = m.combine(src_slab, src_slab, 2, 0)
                            for k in range(K_other):
                                s_k = src_slab.view((O, vc), offset=8 * k * O * vc)
                                d_k = precomputed_sources.view((O, V), offset=8 * k * O * V)
                                session.copy_2d(s_k, d_k, dst_col=v0)

                omega = m.combine(matrices["V_" + other], matrices["J_" + other], 1, 2)
                target = session.gemm_at_b(local[side], session.gemm(omega, virtuals[side]))
                directional = session.empty((O, C), zero=True)
                targets, outputs = {"ind": target}, {"ind": directional}
                if exchange:
                    jp = session.gemm_at_b(rotations[side], jp_occ)
                    targets["exch"] = exchange_induction_target(
                        session, matrices, local[side], virtuals[side], jp, side=side)
                    outputs["exch"] = session.empty((O, C), zero=True)

                wfn_side = monomer_wfns.get(side) if monomer_wfns else None
                use_wfn_cphf = bool(coupled and wfn_side is not None and wfn_side.jk() is not None)
                response = None
                response_outputs = None
                pending_cphf = []
                cphf_batch_max = min(16, max(1, (128 * 1024**2) // max(1, 8 * O * V)))

                if coupled:
                    response_outputs = {name: session.empty((O, C), zero=True) for name in targets}
                    if not use_wfn_cphf:
                        response = HFResponseOperator(provider, occupied[side], virtuals[side],
                                                      {"o": energies[o], "v": energies[v]})

                    def _flush_wfn_cphf():
                        if not pending_cphf:
                            return
                        from psi4 import core
                        from ... import p4util
                        cols = [c for c, _ in pending_cphf]
                        rhs_mats = [mat for _, mat in pending_cphf]
                        pending_cphf.clear()
                        # Prefer device-resident CG unless integral-direct DF is active.
                        use_dev_cg = not core.get_option("SCF", "CUEST_DF_INTEGRAL_DIRECT")
                        stash = p4util.OptionsState(["CUEST_DEVICE_CG"])
                        try:
                            core.set_global_option("CUEST_DEVICE_CG", use_dev_cg)
                            tol = min(float(response_options["rtol"]), 1e-10)
                            sols = wfn_side.cphf_solve(rhs_mats, tol, int(response_options["max_iterations"]), 0)
                            if not wfn_side.cphf_converged():
                                raise RuntimeError(f"GPU FISAPT coupled induction ({side}) failed to converge")
                            stats = wfn_side.cphf_device_stats()
                            nfock = int(wfn_side.cphf_nfock_builds())
                        finally:
                            stash.restore()
                        with session.scope():
                            for col, sol in zip(cols, sols):
                                amp_dev = session.upload(np.asarray(sol.np, dtype=np.float64))
                                amplitudes = session.gemm_at_b(rotations[side], amp_dev)
                                session.launch("reduce_induction_source", min(65535, O), 128,
                                               [O, V, C, col, amplitudes, targets["ind"], targets.get("exch"),
                                                response_outputs["ind"], response_outputs.get("exch")])
                        diagnostics.append({
                            "direction": side,
                            "source_columns": cols,
                            "backend": "cuest_device_cg" if use_dev_cg else "cuest_jk_cphf",
                            "nfock_builds": nfock,
                            "device_stats": dict(stats),
                        })

                    def solve_source(source, column):
                        if use_wfn_cphf:
                            from psi4 import core
                            rhs_host = session.download(source)
                            pending_cphf.append((column, core.Matrix.from_array(rhs_host)))
                            if len(pending_cphf) >= cphf_batch_max:
                                _flush_wfn_cphf()
                            return
                        solved = response.solve(source, **response_options)
                        amplitudes = session.gemm_at_b(rotations[side], solved.amplitudes)
                        session.launch("reduce_induction_source", min(65535, O), 128,
                                       [O, V, C, column, amplitudes, targets["ind"], targets.get("exch"),
                                        response_outputs["ind"], response_outputs.get("exch")])
                        diagnostics.append({"direction": side, "source_column": column,
                                            "iterations": solved.iterations,
                                            "absolute_residual": solved.absolute_residual,
                                            "relative_residual": solved.relative_residual,
                                            "operator_work_plan": response.work_plan})

                # Nuclear sources (skip zero-charge atoms of other fragment).
                negative = m.combine(charges, charges, -1, 0)
                for atom in active_atoms_map[other]:
                    with session.scope():
                        potential_ao = potential.compute_device(xyz.view((1, 3), offset=24 * atom),
                                                                negative.view((1,), offset=8 * atom))
                        source = session.gemm_at_b(occupied[side], session.gemm(potential_ao, virtuals[side]))
                        uncoupled_source(session, source, {"o": energies[o], "v": energies[v]}, rotations[side],
                                         targets, outputs, column=atom)
                        if coupled:
                            solve_source(source, atom)

                # Electronic localized-orbital sources (precomputed or K-chunked).
                if precomputed_sources is not None:
                    for k in range(K_other):
                        with session.scope():
                            source = precomputed_sources.view((O, V), offset=8 * k * O * V)
                            uncoupled_source(session, source, {"o": energies[o], "v": energies[v]}, rotations[side],
                                             targets, outputs, column=N + k)
                            if coupled:
                                solve_source(source, N + k)
                else:
                    for k0 in range(0, K_other, k_blk):
                        kc = min(k_blk, K_other - k0)
                        with session.scope():
                            chunk_sources = session.empty((kc, O, V))
                            diag_k = m.window(diagonal, k0, kc)
                            for v0 in range(0, V, v_blk):
                                vc = min(v_blk, V - v0)
                                with session.scope():
                                    v_win = virtuals[side] if (v0 == 0 and vc == V) else m.window(virtuals[side], v0, vc)
                                    block = provider.compute_device({"ov": (occupied[side], v_win)})["ov"]
                                    src_slab = session.gemm_at_b(diag_k, block.view((Q, O * vc)))
                                    src_slab = m.combine(src_slab, src_slab, 2, 0)
                                    for k_rel in range(kc):
                                        s_k = src_slab.view((O, vc), offset=8 * k_rel * O * vc)
                                        d_k = chunk_sources.view((O, V), offset=8 * k_rel * O * V)
                                        session.copy_2d(s_k, d_k, dst_col=v0)
                            for k_rel in range(kc):
                                with session.scope():
                                    source = chunk_sources.view((O, V), offset=8 * k_rel * O * V)
                                    uncoupled_source(session, source, {"o": energies[o], "v": energies[v]},
                                                     rotations[side], targets, outputs, column=N + k0 + k_rel)
                                    if coupled:
                                        solve_source(source, N + k0 + k_rel)

                # External potential source (column N + K_other) when fragment `other` has one.
                ext_key = f"V{other}_extern"
                if external_terms and external_terms.get(ext_key) is not None:
                    with session.scope():
                        ext_raw = external_terms[ext_key]
                        ext_dev = ext_raw if isinstance(ext_raw, DeviceArray) else session.upload(
                            np.asarray(ext_raw, dtype=np.float64))
                        source_ext = session.gemm_at_b(occupied[side], session.gemm(ext_dev, virtuals[side]))
                        uncoupled_source(session, source_ext, {"o": energies[o], "v": energies[v]},
                                         rotations[side], targets, outputs, column=N + K_other)
                        if coupled:
                            solve_source(source_ext, N + K_other)

                if coupled and use_wfn_cphf:
                    _flush_wfn_cphf()

                if side == "A":
                    scatter_matrix(session, directional, target_output, N, 0)
                else:
                    scatter_matrix(session, m.window(directional, transpose=True), target_output, 0, N)
                if exchange:
                    if side == "A":
                        scatter_matrix(session, outputs["exch"], xab, N, 0)
                    else:
                        scatter_matrix(session, m.window(outputs["exch"], transpose=True), xba, 0, N)
                if coupled:
                    if side == "A":
                        scatter_matrix(session, response_outputs["ind"], cab, N, 0)
                        scatter_matrix(session, response_outputs["exch"], cxab, N, 0)
                    else:
                        scatter_matrix(session, m.window(response_outputs["ind"], transpose=True), cba, 0, N)
                        scatter_matrix(session, m.window(response_outputs["exch"], transpose=True), cxba, 0, N)
    ind = Ind20uDevice(ab, ba, sum_values(session, ab), sum_values(session, ba))
    if not exchange:
        return ind
    ex = Ind20uDevice(xab, xba, sum_values(session, xab), sum_values(session, xba))
    combined_ab, combined_ba = m.combine(ab, xab), m.combine(ba, xba)
    uncoupled = Find20uDevice(ind, ex, combined_ab, combined_ba,
                              sum_values(session, combined_ab), sum_values(session, combined_ba))
    if not coupled:
        return uncoupled
    ci = Ind20uDevice(cab, cba, sum_values(session, cab), sum_values(session, cba))
    cx = Ind20uDevice(cxab, cxba, sum_values(session, cxab), sum_values(session, cxba))
    combined_cab, combined_cba = m.combine(cab, cxab), m.combine(cba, cxba)
    response_value = CoupledComponentsDevice(
        ci, cx, combined_cab, combined_cba,
        sum_values(session, combined_cab), sum_values(session, combined_cba))
    return CoupledFindDevice(uncoupled, response_value, tuple(diagnostics))


# ---------------------------------------------------------------------------
# Final fragment matrix cuBLAS normalization
# ---------------------------------------------------------------------------

def scale_factor(session, values, *, total=None):
    """Exchange target/summed S² matrix, or (Ind+ExchInd+dHF)/(Ind+ExchInd).

    ``values`` contains final upstream scalar results, not factors or response
    amplitudes. Every zero denominator (including zero/zero) and every
    nonfinite ratio fails closed. No identity fallback or denominator clamp.
    """
    session.check()
    values = np.asarray(values)
    if (values.dtype != np.float64 or values.shape != ((3,) if total is None else (1,))
            or not np.isfinite(values).all()):
        raise ValueError("Explicit finite FP64 final scaling scalars required")
    if total is not None:
        DeviceMath(session).require(total)
        if total.shape != (1,):
            raise ValueError("Device exchange total must be a scalar")
        base = float(session.download(total)[0])
        target = float(values[0])
    else:
        base = float(values[0]) + float(values[1])
        target = base + float(values[2])
    if not (math.isfinite(base) and math.isfinite(target)) or base == 0.0:
        raise FloatingPointError("Undefined/nonfinite GPU fragment scaling ratio")
    ratio = target / base
    if not math.isfinite(ratio):
        raise FloatingPointError("Undefined/nonfinite GPU fragment scaling ratio")
    return float(ratio)


def apply_scale(session, value, factor):
    m = DeviceMath(session)
    m.require(value)
    if len(value.shape) != 2:
        raise ValueError("A device matrix and validated scalar factor are required")
    if isinstance(factor, DeviceArray):
        m.require(factor)
        if factor.shape != (1,):
            raise ValueError("A device matrix and validated scalar factor are required")
        alpha = float(session.download(factor)[0])
    elif not isinstance(factor, bool) and isinstance(factor, (int, float)):
        alpha = float(factor)
    else:
        raise ValueError("A device matrix and validated scalar factor are required")
    if not math.isfinite(alpha):
        raise FloatingPointError("Undefined/nonfinite GPU fragment scaling ratio")
    return session.geam(value, value, alpha=alpha, beta=0.0)


# ---------------------------------------------------------------------------
# Top-level bounded HF fragment workflow
# ---------------------------------------------------------------------------

def fragment_terms(provider, rifit, minimal, matrices, energies, xyz, za, zb, *,
                   frozen=(0, 0), block_size=24, scaling=None, factor_cache_bytes=0,
                   external_terms=None, monomer_wfns=None, do_dispersion=True):
    """Consume an unprepared owned JKFIT provider; retain one gauge through RI.

    Returns final host arrays/scalars only. Downloaded U/L is output for
    interpretation/oracle checks, never an input to another production term.
    When ``do_dispersion=False``, returns Phase-1 fragment terms and active IBO
    rotations so the caller can close the JKFIT plan before opening RIFIT.
    """
    if not isinstance(provider, CuESTDFMOProvider):
        raise TypeError("Strict owned cuEST DFMO provider required for GPU FISAPT")
    session = provider.session
    scaling = {} if scaling is None else scaling
    if not isinstance(scaling, dict) or set(scaling) - {"exchange", "induction"}:
        raise ValueError("Only native exchange and coupled delta-HF fragment scaling are supported")
    if type(block_size) is not int or block_size < 1 or len(frozen) != 2:
        raise ValueError("Positive block size and two frozen occupied counts required")
    if type(factor_cache_bytes) is not int or factor_cache_bytes < 0:
        raise ValueError("Dispersion factor cache needs a nonnegative integer byte budget")
    if (set(matrices) != set(HF_FIELDS) | {"J_O"} or set(energies) != set("abrs")
            or any(type(n) is not int or n < 0 for n in frozen)):
        raise ValueError("Complete raw HF cache and nonnegative frozen counts required")
    for name, value in matrices.items():
        if (not isinstance(value, np.ndarray) or value.dtype != np.float64
                or value.ndim != 2 or value.shape[0] != provider.nao
                or value.shape[1] < 1 or not np.isfinite(value).all()
                or (name not in ("Cocc_A", "Cocc_B", "Cvir_A", "Cvir_B")
                    and value.shape[1] != provider.nao)):
            raise ValueError(f"Invalid raw HF matrix {name}")
    for name, key in zip("abrs", ("Cocc_A", "Cocc_B", "Cvir_A", "Cvir_B")):
        value = energies[name]
        if (not isinstance(value, np.ndarray) or value.dtype != np.float64
                or value.shape != (matrices[key].shape[1],) or not np.isfinite(value).all()):
            raise ValueError("Complete finite native FP64 orbital energies required")
    A, B = (matrices["Cocc_" + side].shape[1] for side in ("A", "B"))
    if frozen[0] >= A or frozen[1] >= B:
        raise NotImplementedError("Bounded GPU FISAPT requires nonempty active occupied spaces")
    N = provider.primary_basis.molecule().natom()
    if any(not isinstance(v, np.ndarray) or v.dtype != np.float64
           or not np.isfinite(v).all() for v in (xyz, za, zb)):
        raise ValueError("Finite FP64 coordinates/nuclear assignments required")
    if xyz.shape != (N, 3) or za.shape != (N,) or zb.shape != (N,):
        raise ValueError("Full dimer atom/charge metadata required")
    started = time.perf_counter()
    # All native resources precede any temporary CUDA allocation scopes.
    overlap = CuESTOverlapBlocks(session, provider.primary_basis, minimal)
    power = CuSolverSymmetricPower(session)
    atoms = np.array(overlap.local_atom_indices, dtype=np.int64)
    provider.prepare_device_compute()
    start_alloc = len(session.allocations)
    pre_ri_end = post_ri_start = None
    primary_error = None
    dispersion = None
    ri_report = None
    potential = CuESTPointPotential(session, provider.primary_basis, num_charges=1)
    try:
        m = DeviceMath(session)
        raw = {name: session.upload(value) for name, value in matrices.items()}
        ed = {name: session.upload(value) for name, value in energies.items()}
        coords, charges_a, charges_b = (session.upload(v) for v in (xyz, za, zb))
        metrics = prepare_iao_metrics(overlap.compute(), power, condition=1e-7)
        ibos = {}
        for side, key, nf in zip(("A", "B"), "ab", frozen):
            iao = build_iao_device(raw["Cocc_" + side], metrics)
            ibos[side] = localize_iao_device(iao, ed[key], atoms, nfrozen=nf,
                                             power=4, convergence=1e-12, max_iterations=50)
        la, lb = ibos["A"].l, ibos["B"].l
        state = felst_device(provider, potential, la, lb, coords, charges_a, charges_b,
                             jkfit_basis=provider.auxiliary_basis,
                             active_atoms=(tuple(np.flatnonzero(za).tolist()),
                                           tuple(np.flatnonzero(zb).tolist())),
                             external_terms=external_terms)
        exch = fexch_device(state, la, lb, raw["Cvir_A"], raw["Cvir_B"],
                            {n: raw[n] for n in ("S", "V_A", "J_A", "V_B", "J_B")}, natoms=N)
        induction = coupled_find_device(
            state, potential,
            {s: raw["Cocc_" + s] for s in ("A", "B")},
            {s: raw["Cvir_" + s] for s in ("A", "B")}, ed,
            {n: raw[n] for n in IND_FIELDS}, coords, charges_a, charges_b,
            external_terms=external_terms, monomer_wfns=monomer_wfns)
        rotations = []
        for side, nf in zip(("A", "B"), frozen):
            u = ibos[side].u
            O = u.shape[0]
            active = O - nf
            rotations.append(m.window(u.view((active, O), offset=nf * O * 8), nf, active))
        if do_dispersion:
            # Defer RIFIT sibling construction until coupled_find_device has released
            # response buffers so JKFIT response and RIFIT never overlap.
            pre_ri_end = len(session.allocations)
            with provider.sibling_provider(rifit) as ri:
                if ri.session is not session:
                    raise RuntimeError("JKFIT/RIFIT must share the original GPU session")
                with session.scope():
                    spaces, corrections, eps = prepare_hf(session, {n: matrices[n] for n in HF_FIELDS},
                                                          energies, frozen_a=frozen[0], frozen_b=frozen[1])
                    dispersion = blocked_device_dispersion(ri, spaces, corrections, eps,
                                                           block_size=block_size, rotations=tuple(rotations),
                                                           factor_cache_bytes=factor_cache_bytes)
                ri_report = ri.report()
            post_ri_start = len(session.allocations)
        device_outputs = {"Elst_AB": state.matrix, "Exch_AB": exch.matrix,
                          "ExchS2_AB": exch.matrix,
                          "IndAB_AB": induction.coupled.combined_ab, "IndBA_AB": induction.coupled.combined_ba}
        scale_reports = {}
        for kind, values in scaling.items():
            factor = scale_factor(session, values, total=exch.total if kind == "exchange" else None)
            for name in (("Exch_AB",) if kind == "exchange" else ("IndAB_AB", "IndBA_AB")):
                device_outputs[name] = apply_scale(session, device_outputs[name], factor)
            scale_reports[kind] = {"factor": float(factor),
                                   "raw_final_scalar_inputs": values.tolist(),
                                   "numerics": "FP64 scalar ratio and cuBLAS matrix scaling"}
        for prefix, value in (("Ind20u", induction.uncoupled.ind20u),
                              ("ExchInd20u", induction.uncoupled.exch_ind20u),
                              ("Ind20r", induction.coupled.induction),
                              ("ExchInd20r", induction.coupled.exchange_induction)):
            device_outputs[prefix + "_AB"] = value.ab
            device_outputs[prefix + "_BA"] = value.ba
        for side in ("A", "B"):
            device_outputs["Qocc0" + side] = ibos[side].q
            device_outputs["Uocc0" + side] = ibos[side].u
            device_outputs["Locc_" + side] = ibos[side].l
        if not do_dispersion:
            device_outputs["_Uact_A"] = rotations[0]
            device_outputs["_Uact_B"] = rotations[1]
        outputs = {name: session.download(value) for name, value in device_outputs.items()}
        localization = {s: {"iterations": ibos[s].jacobi.iterations,
                            "converged": ibos[s].jacobi.converged,
                            "jacobi_work_plan": ibos[s].jacobi.work_plan,
                            "iao_work_plan": ibos[s].iao.work_plan} for s in ("A", "B")}
        response = induction.response_diagnostics
    except BaseException as error:
        primary_error = error
        session.failed = True
        raise
    finally:
        owned = list(session.allocations[start_alloc:pre_ri_end])
        if post_ri_start is not None:
            owned.extend(session.allocations[post_ri_start:])
        pending = [item for item in owned if not item.freed]
        try:
            def _release_workflow():
                session.synchronize_device()
                _cleanup(None, [item.free for item in reversed(pending)])
            if pending:
                _cleanup(primary_error, [_release_workflow])
        finally:
            potential.close()
            session.allocations[start_alloc:] = [
                item for item in session.allocations[start_alloc:] if not item.freed]
    if do_dispersion:
        # Final output layout only; pair combination and all sums already ran on GPU.
        full = np.zeros((N + A + 1, N + B + 1), dtype=np.float64)
        pairs = dispersion["Disp0 occupied pairs"]
        full[N + frozen[0]:N + A, N + frozen[1]:N + B] = pairs
        outputs["Disp_AB"] = full
        outputs["Disp20 occupied pairs"] = dispersion["Disp20 occupied pairs"]
        outputs["Exch-Disp20 occupied pairs"] = dispersion["Exch-Disp20 occupied pairs"]
    if any(not np.isfinite(value).all() for value in outputs.values()):
        raise FloatingPointError("Nonfinite final GPU fragment outputs")
    meta = {
        "FISAPT execution": {
            "backend": "CUDA_CUEST_SHARED_IBO_EXPERIMENTAL",
            "same_session": bool(do_dispersion), "gpu_localization": localization, "response": response,
            "electrostatics_work_plan": state.work_plan,
            "scaling": scale_reports,
            "jkfit_producer": provider.report(), "rifit_producer": ri_report,
            "dispersion": dispersion["Disp0 execution"] if dispersion is not None else None,
            "workflow_seconds_excluding_outer_factory_cleanup": time.perf_counter() - started,
            "raw_hf_upload_bytes": sum(v.nbytes for v in matrices.values()) +
                sum(v.nbytes for v in energies.values()) +
                sum(matrices[n].nbytes for n in HF_FIELDS) + sum(v.nbytes for v in energies.values()),
            "scope": "Two unlinked spherical HF fragments (with optional external potentials), C-assignment, "
                     "S^2 exchange with optional canonical normalization and coupled induction with optional "
                     "delta-HF scaling; signed coupled/uncoupled induction and dispersion; one resident IBO gauge.",
        }
    }
    if dispersion is not None:
        meta["Disp20,u"] = dispersion["Disp20,u"]
        meta["Exch-Disp20,u"] = dispersion["Exch-Disp20,u"]
    return outputs, meta


def _as_np(value):
    return np.asarray(value.np if hasattr(value, "np") else value, dtype=np.float64)


def fisapt_cuda(cache, dimer_wfn, wfn_A, wfn_B, *, provider_factory=None, block_size=24,
                scalars=None, factor_cache_bytes=0, external_potentials=None,
                release_sapt_jk=None):
    """Bounded automatic GPU fragment continuation; never CPU localization/factors.

    Independent of Einsums2: consumes standard ``psi4.core.Matrix`` / ``Vector``
    entries produced by either ``sapt_jk_terms`` or ``sapt_jk_terms_ein``.
    """
    from psi4 import core

    if type(factor_cache_bytes) is not int or factor_cache_bytes < 0:
        raise ValueError("Dispersion factor cache needs a nonnegative integer byte budget")
    if provider_factory is None:
        provider_factory = default_cuda_provider_factory
    mol = dimer_wfn.molecule()
    # Molecule::get_fragments returns [first, last_exclusive) pairs, NOT atom lists.
    fragments = [list(range(first, last)) for first, last in mol.get_fragments()]
    if (dimer_wfn.nirrep() != 1 or len(fragments) != 2
            or sorted(i for f in fragments for i in f) != list(range(mol.natom()))):
        raise NotImplementedError("GPU FISAPT requires exactly two unlinked C1 fragments")
    primary = dimer_wfn.basisset()
    require_spherical_basis(primary, role="primary")
    jkfit = core.BasisSet.build(mol, "DF_BASIS_SCF", core.get_option("SCF", "DF_BASIS_SCF"),
                                "JKFIT", core.get_global_option("BASIS"), puream=1)
    rifit = core.BasisSet.build(mol, "DF_BASIS_MP2", core.get_option("DFMP2", "DF_BASIS_MP2"),
                                "RIFIT", core.get_global_option("BASIS"), puream=1)
    minimal = core.BasisSet.build(mol, "BASIS", core.get_global_option("MINAO_BASIS"), puream=1)
    for value in (jkfit, rifit, minimal):
        require_spherical_basis(value, role="auxiliary")
    matrices = {n: _as_np(cache[n]) for n in (*HF_FIELDS, "J_O")}
    energies = {n: _as_np(cache[key]) for n, key in zip(
        "abrs", ("eps_occ_A", "eps_occ_B", "eps_vir_A", "eps_vir_B"))}
    frozen = tuple(w.basisset().n_frozen_core(core.get_global_option("FREEZE_CORE"), w.molecule())
                   for w in (wfn_A, wfn_B))
    xyz = np.array([[mol.x(i), mol.y(i), mol.z(i)] for i in range(mol.natom())], dtype=np.float64)
    charges = [np.zeros(mol.natom(), dtype=np.float64) for _ in fragments]
    for values, fragment in zip(charges, fragments):
        for i in fragment:
            values[i] = mol.Z(i)
    # Optional fragment external potentials (A, B); environment C is already in monomer orbitals.
    external_terms = {}
    if "VA_extern" in cache:
        external_terms["VA_extern"] = _as_np(cache["VA_extern"])
        ext_a = wfn_A.external_pot()
        if ext_a is not None:
            nuc_b = np.zeros(mol.natom(), dtype=np.float64)
            for b_idx in fragments[1]:
                if charges[1][b_idx] != 0.0:
                    atom_mol = core.Molecule.from_arrays(
                        geom=np.array([[mol.x(b_idx), mol.y(b_idx), mol.z(b_idx)]]),
                        elez=np.array([int(round(charges[1][b_idx]))]),
                        units="Bohr", fix_com=True, fix_orientation=True, fix_symmetry="c1")
                    nuc_b[b_idx] = ext_a.computeNuclearEnergy(atom_mol)
            external_terms["extern_a_nuc_b"] = nuc_b
    if "VB_extern" in cache:
        external_terms["VB_extern"] = _as_np(cache["VB_extern"])
        ext_b = wfn_B.external_pot()
        if ext_b is not None:
            nuc_a = np.zeros(mol.natom(), dtype=np.float64)
            for a_idx in fragments[0]:
                if charges[0][a_idx] != 0.0:
                    atom_mol = core.Molecule.from_arrays(
                        geom=np.array([[mol.x(a_idx), mol.y(a_idx), mol.z(a_idx)]]),
                        elez=np.array([int(round(charges[0][a_idx]))]),
                        units="Bohr", fix_com=True, fix_orientation=True, fix_symmetry="c1")
                    nuc_a[a_idx] = ext_b.computeNuclearEnergy(atom_mol)
            external_terms["extern_b_nuc_a"] = nuc_a
    if "VA_extern" in external_terms and "VB_extern" in external_terms:
        external_terms["extern_extern_IE"] = float(cache.get("extern_extern_IE", 0.0))
    scaling = {}
    if core.get_option("FISAPT", "FISAPT_FSAPT_EXCH_SCALE"):
        if scalars is None or "Exch10" not in scalars:
            raise ValueError("GPU fragment exchange scaling requires canonical Exch10")
        scaling["exchange"] = np.array([scalars["Exch10"]], dtype=np.float64)
    if core.get_option("FISAPT", "FISAPT_FSAPT_IND_SCALE"):
        if scalars is None or any(n not in scalars for n in ("Ind20,r", "Exch-Ind20,r")):
            raise ValueError("GPU fragment induction scaling requires canonical coupled HF scalars")
        scaling["induction"] = np.array([scalars["Ind20,r"], scalars["Exch-Ind20,r"],
                                         scalars.get("Delta HF Correction", 0.0)], dtype=np.float64)
    started = time.perf_counter()
    # Phase 1: JKFIT localization, electrostatics, exchange, and coupled induction.
    with provider_factory(primary, jkfit) as provider:
        with provider:
            provider.validate_basis(primary, jkfit)
            check_dfmo_matches_scf_df_mode(provider)
            arrays, data = fragment_terms(
                provider, rifit, minimal, matrices, energies, xyz, *charges,
                frozen=frozen, block_size=block_size, scaling=scaling,
                factor_cache_bytes=factor_cache_bytes,
                external_terms=external_terms or None,
                monomer_wfns={"A": wfn_A, "B": wfn_B},
                do_dispersion=False)
    # Release sapt_jk and JKFIT DFMO plans completely before opening RIFIT dispersion.
    if callable(release_sapt_jk):
        release_sapt_jk()
    u_act_a = arrays.pop("_Uact_A")
    u_act_b = arrays.pop("_Uact_B")
    # Phase 2: RIFIT localized GPU dispersion reusing the exact Phase-1 IBO gauge.
    with provider_factory(primary, rifit) as ri:
        if not isinstance(ri, CuESTDFMOProvider):
            raise TypeError("Strict owned cuEST DFMO provider required for GPU FISAPT dispersion")
        with ri:
            ri.validate_basis(primary, rifit)
            check_dfmo_matches_scf_df_mode(ri)
            ri.prepare_device_compute()
            with ri.session.scope():
                spaces, corrections, eps = prepare_hf(
                    ri.session, {n: matrices[n] for n in HF_FIELDS},
                    energies, frozen_a=frozen[0], frozen_b=frozen[1])
                rotations = (ri.session.upload(u_act_a), ri.session.upload(u_act_b))
                dispersion = blocked_device_dispersion(
                    ri, spaces, corrections, eps, block_size=block_size,
                    rotations=rotations, factor_cache_bytes=factor_cache_bytes)
            ri_report = ri.report()
    N = mol.natom()
    A, B = matrices["Cocc_A"].shape[1], matrices["Cocc_B"].shape[1]
    full = np.zeros((N + A + 1, N + B + 1), dtype=np.float64)
    full[N + frozen[0]:N + A, N + frozen[1]:N + B] = dispersion["Disp0 occupied pairs"]
    arrays["Disp_AB"] = full
    arrays["Disp20 occupied pairs"] = dispersion["Disp20 occupied pairs"]
    arrays["Exch-Disp20 occupied pairs"] = dispersion["Exch-Disp20 occupied pairs"]
    data["Disp20,u"] = dispersion["Disp20,u"]
    data["Exch-Disp20,u"] = dispersion["Exch-Disp20,u"]
    data["FISAPT execution"]["rifit_producer"] = ri_report
    data["FISAPT execution"]["dispersion"] = dispersion["Disp0 execution"]
    work = dict(cache)
    work.update({name: core.Matrix.from_array(value) for name, value in arrays.items()})
    for side, values in zip(("A", "B"), charges):
        work["Z" + side] = core.Vector.from_array(values)
        work["Z" + side].name = "Z" + side
    data["FISAPT execution"]["entrypoint_seconds_including_factory_cleanup"] = time.perf_counter() - started
    return work, data


def fisapt_cuda_drop(cache, dimer_wfn, *, external_potentials=None):
    """Serialize final GPU results with the existing writer, no native FISAPT.

    The writer only needs molecule/vectors/matrices accessors. A data-only
    adapter avoids constructing a CPU FISAPT/DFHelper object just for output.
    Scalar/wavefunction variables are already set by the public SAPT driver.
    """
    from types import SimpleNamespace
    from psi4 import core
    from ... import p4util
    from . import fisapt_proc

    adapter = SimpleNamespace(
        molecule=dimer_wfn.molecule,
        vectors=lambda: {name: cache[name] for name in ("ZA", "ZB")},
        matrices=lambda: cache,
    )
    stash = p4util.OptionsState(["FISAPT", "FISAPT_DO_FSAPT_DISP"])
    try:
        core.set_local_option("FISAPT", "FISAPT_DO_FSAPT_DISP", core.get_option("SAPT", "SAPT_DFT_DO_DISP"))
        fisapt_proc.fisapt_fdrop(adapter, external_potentials=external_potentials)
    finally:
        stash.restore()

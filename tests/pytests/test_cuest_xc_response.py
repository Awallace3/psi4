"""Focused cuEST XC response kernel (compute_Vx) correctness and parity tests."""

import numpy as np
import pytest
import psi4

from addons import using, uusing

pytestmark = [pytest.mark.psi, pytest.mark.api, pytest.mark.quick]

_GRIDS = ["host", pytest.param("cuest", marks=[*using("cuest"), *using("cuda_cc8"), pytest.mark.cuest])]
_KINDS = ["singlet", "triplet", "uks"]


@pytest.fixture(autouse=True)
def _reset_cuest_options():
    yield
    psi4.set_options({
        "use_cuest": False, "cuest_xc": False,
        "cuest_xc_response_host_libxc": False, "cuest_xc_response_budget_mb": 2000, "print": 1,
    })


def _M(array):
    return psi4.core.Matrix.from_array(np.ascontiguousarray(array))


def _wavefunction(method="pbe0", unrestricted=False, symmetry="c1"):
    psi4.set_num_threads(2)
    mol = psi4.geometry(f"""
        {1 if unrestricted else 0} {2 if unrestricted else 1}
        O
        H 1 0.96
        H 1 0.96 2 104.5
        symmetry {symmetry}
    """)
    psi4.set_options({
        "basis": "cc-pvdz", "df_basis_scf": "cc-pvdz-jkfit",
        "scf_type": "df", "reference": "uhf" if unrestricted else "rhf",
        "save_jk": True, "e_convergence": 1.e-11, "d_convergence": 1.e-10,
        "use_cuest": False, "cuest_xc": False, "cuest_mixed_precision": False,
        "dft_radial_points": 75, "dft_spherical_points": 302,
    })
    return psi4.energy(method, molecule=mol, return_wfn=True)[1]


def _potential(wfn, grid, polarized=None, name=None):
    gpu = grid == "cuest"
    psi4.set_options({"use_cuest": gpu, "cuest_xc": gpu, "cuest_mixed_precision": False})
    functional = wfn.functional()
    restricted = wfn.same_a_b_orbs() and not polarized
    if name is not None:
        functional = psi4.driver.dft.build_superfunctional(name, restricted)[0]
    V = psi4.core.VBase.build(wfn.basisset(), functional, "RV" if restricted else "UV")
    V.initialize()
    assert V.uses_cuest_xc() == gpu
    return V


def _set_reference(V, Cs):
    V.set_D([_M(c @ c.T) for c in Cs])
    V.set_Cocc([_M(c) for c in Cs])


def _potential_at(V, Cs):
    _set_reference(V, Cs)
    out = [psi4.core.Matrix(c.shape[0], c.shape[0]) for c in Cs]
    V.compute_V(out)
    return [o.np.copy() for o in out]


def _occupied(wfn, unrestricted):
    Cs = [wfn.Ca_subset("AO", "OCC").np.copy()]
    if unrestricted:
        Cs.append(wfn.Cb_subset("AO", "OCC").np.copy())
    return Cs


def _virtual(wfn, unrestricted):
    Cs = [wfn.Ca_subset("AO", "VIR").np.copy()]
    if unrestricted:
        Cs.append(wfn.Cb_subset("AO", "VIR").np.copy())
    return Cs


def _apply(V, kind, Dx):
    nbf = Dx[0].shape[0]
    ret = [psi4.core.Matrix(nbf, nbf) for _ in Dx]
    inputs = [_M(d) for d in Dx]
    if kind == "triplet":
        V.compute_Vx_full(inputs, ret, False)
    else:
        V.compute_Vx(inputs, ret)
    return [r.np.copy() for r in ret]


def _apply_factored(V, kind, left, right):
    nbf = left[0].shape[0]
    ret = [psi4.core.Matrix(nbf, nbf) for _ in left]
    L, R = [_M(x) for x in left], [_M(x) for x in right]
    if kind == "triplet":
        V.compute_Vx_full_factored(L, R, ret, False)
    else:
        V.compute_Vx_factored(L, R, ret)
    return [r.np.copy() for r in ret]


def _assert_close(ref, got, atol, rtol=0.0):
    assert len(ref) == len(got)
    for a, b in zip(ref, got):
        np.testing.assert_allclose(b, a, atol=atol + rtol * np.abs(a).max(), rtol=0)


def _kind_setup(method, kind, grid):
    unrestricted = kind == "uks"
    wfn = _wavefunction(method, unrestricted)
    V = _potential(wfn, grid)
    Cs = _occupied(wfn, unrestricted)
    _set_reference(V, Cs)
    return wfn, V, Cs, _virtual(wfn, unrestricted)


@pytest.mark.parametrize("grid", _GRIDS)
@pytest.mark.parametrize("kind", _KINDS)
@pytest.mark.parametrize("method", ["svwn", "blyp", "pbe0", "lrc-wpbe"])
def test_vx_finite_difference(method, kind, grid):
    """Vx matches central finite differences of compute_V on the same grid (dense & factored)."""
    wfn, V, Cs, _ = _kind_setup(method, kind, grid)
    rng = np.random.default_rng(7)
    Us = [rng.normal(size=c.shape) * 0.1 for c in Cs]
    oracle = _potential(wfn, grid, polarized=True, name=method) if kind == "triplet" else V
    eps = 1.e-4
    if kind == "triplet":
        plus = _potential_at(oracle, [Cs[0] + eps * Us[0], Cs[0] - eps * Us[0]])[0]
        minus = _potential_at(oracle, [Cs[0] - eps * Us[0], Cs[0] + eps * Us[0]])[0]
        expected = [0.25 * (plus - minus) / eps]
    else:
        plus = _potential_at(oracle, [c + eps * u for c, u in zip(Cs, Us)])
        minus = _potential_at(oracle, [c - eps * u for c, u in zip(Cs, Us)])
        scale = 0.5 if kind == "singlet" else 1.0
        expected = [scale * (p - m) / (2 * eps) for p, m in zip(plus, minus)]
    _set_reference(V, Cs)
    Dx = [u @ c.T + c @ u.T for c, u in zip(Cs, Us)]
    dense = _apply(V, kind, Dx)
    _assert_close(expected, dense, atol=2.e-8)
    factored = _apply_factored(
        V, kind,
        [np.hstack([u, c]) for c, u in zip(Cs, Us)],
        [np.hstack([c, u]) for c, u in zip(Cs, Us)],
    )
    _assert_close(dense, factored, atol=1.e-11)


@pytest.mark.parametrize("grid", _GRIDS)
@pytest.mark.parametrize("kind", _KINDS)
@pytest.mark.parametrize("method", ["svwn", "pbe0"])
def test_vx_algebra(method, kind, grid):
    """Symmetry, linearity, antisymmetry annihilation, batching, cross-spin, and zero-rank factors."""
    wfn, V, Cs, Cv = _kind_setup(method, kind, grid)
    rng = np.random.default_rng(11)
    nbf, nspin = Cs[0].shape[0], len(Cs)

    def response():
        xs = [rng.normal(size=(o.shape[1], v.shape[1])) * 0.1 for o, v in zip(Cs, Cv)]
        return xs, [o @ x @ v.T for o, x, v in zip(Cs, xs, Cv)]

    x1, D1 = response()
    _, D2 = response()
    V1, V2 = _apply(V, kind, D1), _apply(V, kind, D2)
    scale = max(np.abs(v).max() for v in V1)
    atol = 1.e-11 * max(1.0, scale)
    assert scale > 1.e-3
    for v in V1:
        np.testing.assert_allclose(v, v.T, atol=atol, rtol=0)
    _assert_close(V1, _apply(V, kind, [d.T for d in D1]), atol)
    _assert_close([np.zeros((nbf, nbf))] * nspin, _apply(V, kind, [d - d.T for d in D1]), atol)
    _assert_close([2 * a - 3 * b for a, b in zip(V1, V2)],
                  _apply(V, kind, [2 * a - 3 * b for a, b in zip(D1, D2)]), 10 * atol)
    _assert_close(V1 + V2, _apply(V, kind, D1 + D2), atol)
    if kind == "uks":
        alpha_only = _apply(V, kind, [D1[0], np.zeros((nbf, nbf))])
        assert np.abs(alpha_only[1]).max() > 1.e-4 * scale
    factored = _apply_factored(V, kind, list(Cs), [v @ x.T for v, x in zip(Cv, x1)])
    _assert_close(V1, factored, atol)
    empty = [np.zeros((nbf, 0))] * nspin
    _assert_close([np.zeros((nbf, nbf))] * nspin, _apply_factored(V, kind, empty, empty), 0.0)


@pytest.mark.parametrize("grid", _GRIDS)
def test_vx_grac_and_unsupported_guards(grid):
    """RKS singlet ignores GRAC in f_xc; triplet GRAC, MGGA (cuEST), and VV10 fail cleanly."""
    psi4.set_options({"dft_grac_shift": 0.1})
    try:
        wfn = _wavefunction("pbe0", False)
        gpu = grid == "cuest"
        psi4.set_options({"use_cuest": gpu, "cuest_xc": gpu, "cuest_mixed_precision": False})
        grac = psi4.core.VBase.build(wfn.basisset(), wfn.functional(), "RV")
        grac.initialize()
    finally:
        psi4.core.revoke_global_option_changed("DFT_GRAC_SHIFT")
        psi4.set_options({"dft_grac_shift": 0.0})
    plain = _potential(wfn, grid, name="pbe0")
    Cs, Cv = _occupied(wfn, False), _virtual(wfn, False)
    Dx = [Cs[0] @ np.random.default_rng(17).normal(size=(Cs[0].shape[1], Cv[0].shape[1])) @ Cv[0].T * 0.1]
    assert np.abs(_potential_at(grac, Cs)[0] - _potential_at(plain, Cs)[0]).max() > 1.e-6
    _assert_close(_apply(plain, "singlet", Dx), _apply(grac, "singlet", Dx), 1.e-12)
    with pytest.raises(RuntimeError, match="GRAC"):
        _apply(grac, "triplet", Dx)
    for bad_method, msg in ([("m06-l", "MGGA"), ("wb97m-v", "VV10")] if grid == "cuest" else [("wb97m-v", "VV10")]):
        Vbad = _potential(wfn, grid, name=bad_method)
        _set_reference(Vbad, Cs)
        with pytest.raises(RuntimeError, match=msg):
            _apply(Vbad, "singlet", [Cs[0] @ Cs[0].T])


@uusing("cuest")
@uusing("cuda_cc8")
@pytest.mark.cuest
@pytest.mark.parametrize("kind", _KINDS)
@pytest.mark.parametrize("method", ["svwn", "pbe0", "lrc-wpbe"])
def test_vx_cuest_routes_and_host_grid(method, kind, tmp_path):
    """Occupied/dense references and CUDA/host LibXC agree to 1e-11; host grid agrees to 1e-4."""
    wfn, host, Cs, Cv = _kind_setup(method, kind, "host")
    Dx = [o @ np.random.default_rng(19).normal(size=(o.shape[1], v.shape[1])) @ v.T * 0.1 for o, v in zip(Cs, Cv)]
    expected_host = _apply(host, kind, Dx)
    out = tmp_path / "routes.out"
    psi4.core.set_output_file(str(out), False)
    try:
        psi4.set_options({"print": 3})
        gpu = _potential(wfn, "cuest")
        results = {}
        for host_libxc in (False, True):
            psi4.set_options({"cuest_xc_response_host_libxc": host_libxc})
            _set_reference(gpu, Cs)
            results["occupied", host_libxc] = _apply(gpu, kind, Dx)
            gpu.set_Cocc([_M(c * 1.01) for c in Cs])
            results["dense", host_libxc] = _apply(gpu, kind, Dx)
    finally:
        psi4.core.close_outfile()
    text = out.read_text()
    assert "reference from occupied factors" in text and "reference from dense D" in text and "host LibXC" in text
    base = results["occupied", False]
    scale = max(np.abs(v).max() for v in base)
    for value in results.values():
        assert max(np.abs(a - b).max() for a, b in zip(base, value)) <= 1.e-11 * max(1.0, scale)
    assert max(np.abs(a - b).max() for a, b in zip(expected_host, base)) <= 1.e-4 * max(1.0, scale)


@uusing("cuest")
@uusing("cuda_cc8")
@pytest.mark.cuest
@pytest.mark.parametrize("kind", ["singlet", "uks"])
def test_vx_cuest_budget_and_option_isolation(kind):
    """CUEST_XC_RESPONSE_BUDGET_MB preserves accuracy; toggling CUEST_XC does not clobber live V."""
    wfn, gpu, Cs, Cv = _kind_setup("pbe0", kind, "cuest")
    Dx = [o @ np.random.default_rng(23).normal(size=(o.shape[1], v.shape[1])) @ v.T * 0.1 for o, v in zip(Cs, Cv)]
    ref = _apply(gpu, kind, Dx)
    scale = max(np.abs(v).max() for v in ref)
    psi4.set_options({"cuest_xc_response_budget_mb": 16})
    small = _potential(wfn, "cuest")
    _set_reference(small, Cs)
    assert max(np.abs(a - b).max() for a, b in zip(ref, _apply(small, kind, Dx))) <= 1.e-11 * max(1.0, scale)
    psi4.set_options({"cuest_xc_response_budget_mb": 0})
    bad = _potential(wfn, "cuest")
    _set_reference(bad, Cs)
    with pytest.raises(Exception, match="CUEST_XC_RESPONSE_BUDGET_MB must be positive"):
        _apply(bad, kind, Dx)
    psi4.set_options({"cuest_xc_response_budget_mb": 2000})
    host = _potential(wfn, "host")
    assert gpu.uses_cuest_xc() and not host.uses_cuest_xc()
    _set_reference(gpu, Cs)
    _assert_close(ref, _apply(gpu, kind, Dx), 1.e-12)
    gpu.finalize()

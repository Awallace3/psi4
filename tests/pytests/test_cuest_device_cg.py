"""Device-resident cuEST CG response solver against host Hessian/CG."""
import numpy as np
import pytest
import psi4
from addons import using

pytestmark = [pytest.mark.psi, pytest.mark.api, pytest.mark.quick, pytest.mark.cuest,
              *using("cuest"), *using("cuda_cc8")]


def _wavefunction(method="pbe0", unrestricted=False, directj=True, gridk=True,
                  gpu_xc=True, symmetry="c1", grac=False, atom=False, neutral_uhf=False, guess=None,
                  mixed_precision=False, ints_tolerance=0.0, gridk_workspace_mb=256):
    psi4.core.clean()
    psi4.core.clean_options()
    psi4.set_num_threads(2)
    if atom:
        mol = psi4.geometry("0 2\nH 0 0 0\nsymmetry c1")
    else:
        mol = psi4.geometry(f"""
            {1 if unrestricted and not neutral_uhf else 0} {2 if unrestricted and not neutral_uhf else 1}
            O
            H 1 0.96
            H 1 0.96 2 104.5
            symmetry {symmetry}
        """)
    psi4.set_options({
        "basis": "cc-pvdz", "df_basis_scf": "cc-pvdz-jkfit",
        "reference": ("uhf" if unrestricted else "rhf") if method == "hf" else
                     ("uks" if unrestricted else "rks"),
        "scf_type": "df", "use_cuest": True, "save_jk": True,
        "guess": guess or ("sad" if unrestricted and not atom and not neutral_uhf else "core"),
        "cuest_j_build": "DIRECT" if directj else "DF",
        "cuest_k_build": "GRID" if gridk else "DF",
        "cuest_xc": gpu_xc,
        "cuest_gridk_workspace_mb": gridk_workspace_mb,
        "cuest_device_cg": False, "cuest_mixed_precision": mixed_precision,
        "dft_radial_points": 35, "dft_spherical_points": 110,
        "dft_pruning_scheme": "none", "ints_tolerance": ints_tolerance,
        "e_convergence": 1.e-11, "d_convergence": 1.e-10,
    })
    if grac:
        psi4.set_options({"dft_grac_shift": 0.1})
    return psi4.energy(method, molecule=mol, return_wfn=True)[1]


def _rhs(wfn, unrestricted, count=3, mixed=True):
    rng = np.random.default_rng(250501)
    rhs = []
    for r in range(count):
        for spin in (("a", "b") if unrestricted else ("a",)):
            sub = getattr(wfn, f"C{spin}_subset")
            shape = (sum(sub("SO", "OCC").coldim()), sum(sub("SO", "VIR").coldim()))
            values = rng.normal(size=shape) * 0.01
            if mixed and r == 1:
                values *= 0
            if mixed and r == count - 1 and count > 3:
                values *= 1.e-18
            rhs.append(psi4.core.Matrix.from_array(values))
    return rhs


def _device_solve(wfn, rhs, tol=1.e-9, maxiter=100):
    psi4.set_options({"cuest_device_cg": True})
    return wfn.cphf_solve(rhs, tol, maxiter, 0)


def _check(wfn, rhs, result, atol=1.e-9, relative_tol=1.e-9):
    assert wfn.cphf_converged()
    for b, ax in zip(rhs, wfn.cphf_Hx(result)):
        np.testing.assert_allclose(ax.np, b.np, atol=atol, rtol=0)
    stats = wfn.cphf_device_stats()
    assert stats["iteration_bulk_host_to_device_bytes"] == 0
    assert stats["iteration_bulk_device_to_host_bytes"] == 0
    assert stats["operator_calls"] > 0
    assert stats["jk_density_slots_submitted"] == (
        stats["operator_calls"] * stats["rhs_count"] * stats["spin_count"])
    tile = stats["ao_rhs_tile"]
    padded = (np.ceil(stats["rhs_count"] / tile) * tile - stats["rhs_count"])
    assert stats["jk_padding_slots_avoided"] == (
        stats["operator_calls"] * padded * stats["spin_count"])
    assert wfn.cphf_nfock_builds() == stats["operator_calls"] * stats["rhs_count"]
    assert stats["iteration_scalar_device_to_host_bytes"] <= (
        stats["operator_calls"] * (stats["rhs_count"] * 8 + 4) + 4
    )
    assert stats["final_max_relative_residual"] <= relative_tol


def test_cuest_device_cg_initial_status():
    wfn = _wavefunction("hf")
    assert wfn.cphf_nfock_builds() == 0
    assert not wfn.cphf_converged()
    assert wfn.cphf_device_stats() == {}


@pytest.mark.parametrize("unrestricted", [False, True])
def test_cuest_response_profile_and_batching(unrestricted):
    """Profile timers, density chunking, and Grid-K workspace budgets preserve the operator."""
    wfn = _wavefunction("pbe0", unrestricted, directj=True, gridk=True, gridk_workspace_mb=64)
    rhs = _rhs(wfn, unrestricted, count=3, mixed=False)
    psi4.set_options({"cuest_response_profile": True})
    expected = [m.np.copy() for m in wfn.cphf_solve(rhs, 1.e-10, 150, 0)]
    assert wfn.cphf_converged()
    for batch_size, budget in ((1, 64), (2, 256)):
        psi4.set_options({"cuest_response_batch_size": batch_size, "cuest_gridk_workspace_mb": budget})
        result = _device_solve(wfn, rhs)
        _check(wfn, rhs, result)
        stats = wfn.cphf_device_stats()
        assert stats["jk_density_batch_size"] == batch_size
        assert stats["jk_variable_workspace_budget_bytes"] == budget * 1000000
        assert stats["jk_workspace_device_bytes"] == max(
            stats["jk_coulomb_workspace_device_bytes"], stats["jk_exchange_workspace_device_bytes"])
        for ref, out in zip(expected, result):
            np.testing.assert_allclose(out.np, ref, atol=1.e-8, rtol=0)


@pytest.mark.parametrize("unrestricted,directj,gridk,symmetric_k", [
    (False, False, False, False),
    (False, True, True, True),
    (True, False, True, False),
    (True, True, False, True),
])
def test_cuest_response_partial_tile(unrestricted, directj, gridk, symmetric_k):
    """The final tile has one real RHS; beta still starts at storage stride two."""
    wfn = _wavefunction("pbe0", unrestricted, directj, gridk)
    rhs = _rhs(wfn, unrestricted, count=3, mixed=False)
    expected = [m.np.copy() for m in wfn.cphf_solve(rhs, 1.e-10, 150, 0)]
    psi4.set_options({"cuest_response_tile_size": 2, "cuest_response_batch_size": 3,
                     "cuest_response_symmetric_k": symmetric_k})
    result = _device_solve(wfn, rhs)
    _check(wfn, rhs, result)
    stats = wfn.cphf_device_stats()
    assert stats["ao_rhs_tile"] == 2 and stats["jk_padding_slots_avoided"] > 0
    actions = stats["operator_calls"]
    nspin = 2 if unrestricted else 1
    batched_calls = 4 if unrestricted else 2
    assert stats["jk_coulomb_calls"] == actions * (batched_calls if directj else 3 * nspin)
    assert stats["jk_exchange_calls"] == actions * (batched_calls if gridk else 2 * nspin)
    assert stats["jk_exchange_density_slots_submitted"] == actions * 3 * nspin
    for ref, out in zip(expected, result):
        np.testing.assert_allclose(out.np, ref, atol=1.e-8, rtol=0)


@pytest.mark.parametrize("method,unrestricted", [
    ("hf", False), ("pbe0", False), ("cam-b3lyp", False), ("lrc-wpbe", True),
])
def test_cuest_response_symmetric_gridk_sum(method, unrestricted):
    """Signed symmetric density replaces general D for K(D)+K(D)^T and preserves borrowed JK."""
    wfn = _wavefunction(method, unrestricted)
    rhs = _rhs(wfn, unrestricted, count=3, mixed=False)
    expected = [m.np.copy() for m in wfn.cphf_solve(rhs, 1.e-10, 150, 0)]
    psi4.set_options({"cuest_response_symmetric_k": True})
    result = _device_solve(wfn, rhs)
    _check(wfn, rhs, result)
    assert wfn.cphf_device_stats()["symmetric_gridk"] == 1
    for ref, out in zip(expected, result):
        np.testing.assert_allclose(out.np, ref, atol=1.e-8, rtol=0)


def test_cuest_response_symmetric_gridk_preserves_general_jk_and_mixed_math():
    """Response symmetric Grid-K cannot mutate general JK, and works in default mixed math."""
    wfn = _wavefunction("hf")
    rng = np.random.default_rng(12)
    nbf = wfn.basisset().nbf()
    left = psi4.core.Matrix.from_array(rng.normal(size=(nbf, 3)) * 0.1)
    right = psi4.core.Matrix.from_array(-rng.normal(size=(nbf, 3)) * 0.1)
    jk = wfn.jk()
    def general_exchange():
        jk.C_clear(); jk.C_left_add(left); jk.C_right_add(right); jk.compute()
        return jk.K()[0].np.copy()
    expected = general_exchange()
    assert np.max(np.abs(expected - expected.T)) > 1.e-4
    psi4.set_options({"cuest_response_symmetric_k": True})
    rhs = _rhs(wfn, False, count=1, mixed=False)
    result = _device_solve(wfn, rhs)
    np.testing.assert_allclose(general_exchange(), expected, atol=1.e-11, rtol=0)
    _check(wfn, rhs, result)

    # Default math mode with production screening
    wfn_mp = _wavefunction("pbe0", unrestricted=True, mixed_precision=True, ints_tolerance=1.e-14)
    rhs_mp = _rhs(wfn_mp, True, count=2, mixed=False)
    ref_mp = [m.np.copy() for m in wfn_mp.cphf_solve(rhs_mp, 1.e-8, 150, 0)]
    psi4.set_options({"cuest_response_symmetric_k": True})
    got_mp = _device_solve(wfn_mp, rhs_mp, tol=1.e-8)
    _check(wfn_mp, rhs_mp, got_mp, relative_tol=1.e-8)
    for ref, out in zip(ref_mp, got_mp):
        np.testing.assert_allclose(out.np, ref, atol=1.e-8, rtol=0)


@pytest.mark.parametrize("method,unrestricted,directj,gridk", [
    ("hf", False, False, False),
    ("svwn", False, False, False),
    ("pbe0", False, True, True),
    ("cam-b3lyp", False, True, False),
    ("hf", True, False, True),
    ("svwn", True, False, False),
    ("pbe0", True, True, True),
    ("cam-b3lyp", True, False, False),
])
def test_cuest_device_cg_matches_host(method, unrestricted, directj, gridk):
    wfn = _wavefunction(method, unrestricted, directj, gridk)
    rhs = _rhs(wfn, unrestricted, count=4)
    expected = [m.np.copy() for m in wfn.cphf_solve(rhs, 1.e-10, 150, 0)]
    assert wfn.cphf_converged() and wfn.cphf_device_stats() == {} and wfn.cphf_nfock_builds() > 0
    got = _device_solve(wfn, rhs)
    _check(wfn, rhs, got)
    for ref, out in zip(expected, got):
        np.testing.assert_allclose(out.np, ref, atol=1.e-8, rtol=0)
    for out in got[(2 if unrestricted else 1):(4 if unrestricted else 2)]:
        np.testing.assert_array_equal(out.np, 0)
    assert wfn.cphf_device_stats()["result_device_to_host_bytes"] == sum(m.np.nbytes for m in rhs)


@pytest.mark.parametrize("unrestricted", [False, True])
def test_cuest_device_cg_zero_empty_tiled_and_noncanonical(unrestricted):
    wfn = _wavefunction("pbe0", unrestricted)
    rhs = _rhs(wfn, unrestricted, count=11)
    psi4.set_options({"cuest_response_symmetric_k": True, "cuest_response_batch_size": 3})
    tiled = _device_solve(wfn, rhs)
    _check(wfn, rhs, tiled)
    stats = wfn.cphf_device_stats()
    assert stats["ao_rhs_tile"] < 11 and stats["jk_density_batch_size"] == 3
    start = 2 if unrestricted else 1
    for out in tiled[start:2 * start]:
        np.testing.assert_array_equal(out.np, 0)

    # Empty & zero RHS, maxiter=0, tol=0
    zero = [m.clone() for m in rhs[:start]]
    for m in zero:
        m.zero()
    for batch in ([], zero):
        out = _device_solve(wfn, batch)
        assert wfn.cphf_converged() and wfn.cphf_device_stats()["operator_calls"] == 0
        for m in out:
            np.testing.assert_array_equal(m.np, 0)
    _device_solve(wfn, rhs[:start], maxiter=0)
    assert not wfn.cphf_converged()
    with pytest.raises(RuntimeError, match="positive finite tolerance"):
        _device_solve(wfn, rhs[:start], tol=0)

    if not unrestricted:
        nocc = sum(wfn.Ca_subset("SO", "OCC").coldim())
        nmo = wfn.Ca().np.shape[1]
        rng = np.random.default_rng(50)
        for lo, hi in ((0, nocc), (nocc, nmo)):
            q, _ = np.linalg.qr(rng.normal(size=(hi - lo, hi - lo)))
            wfn.Ca().np[:, lo:hi] = wfn.Ca().np[:, lo:hi] @ q
        r1 = _rhs(wfn, False, count=1, mixed=False)
        _check(wfn, r1, _device_solve(wfn, r1))


@pytest.mark.parametrize("gridk", [False, True])
def test_cuest_device_cg_empty_beta_borrowed_k_and_grac(gridk):
    # Empty beta (H atom)
    wfn_h = _wavefunction("hf", unrestricted=True, atom=True, gridk=gridk, directj=gridk)
    rhs_h = _rhs(wfn_h, True, mixed=False)
    psi4.set_options({"cuest_response_symmetric_k": True, "cuest_response_tile_size": 2,
                     "cuest_response_batch_size": 3})
    res_h = _device_solve(wfn_h, rhs_h)
    _check(wfn_h, rhs_h, res_h)
    for b in res_h[1::2]:
        assert b.np.shape[0] == 0

    if not gridk:
        # Borrowed bare-K plan + GRAC
        wfn = _wavefunction("pbe0", grac=True)
        wfn.jk().set_omega_alpha(1.0)
        rhs = _rhs(wfn, False, mixed=False)
        _check(wfn, rhs, _device_solve(wfn, rhs))
        assert wfn.jk().get_omega_alpha() == 1.0 and wfn.jk().get_omega_beta() == 0.0


def test_cuest_device_cg_guards_and_negative_curvature():
    wfn = _wavefunction("hf")
    for opt, val, match in (
        ("cuest_response_batch_size", -1, "CUEST_RESPONSE_BATCH_SIZE must be nonnegative"),
        ("cuest_response_tile_size", 9, "CUEST_RESPONSE_TILE_SIZE must be between"),
    ):
        psi4.set_options({opt: val})
        with pytest.raises(RuntimeError, match=match):
            _device_solve(wfn, _rhs(wfn, False, count=1))
        psi4.set_options({opt: 0})

    with pytest.raises(RuntimeError, match="occupied x virtual"):
        _device_solve(wfn, [psi4.core.Matrix.from_array(np.ones((1, 1)))])
    rhs = _rhs(wfn, False, count=1, mixed=False)
    rhs[0].np[0, 0] = np.nan
    with pytest.raises(RuntimeError, match="nonfinite"):
        _device_solve(wfn, rhs)

    # Mismatched JK rejected cleanly while keeping valid plan intact
    wrong_basis = psi4.core.BasisSet.build(wfn.molecule(), "ORBITAL", "sto-3g")
    wrong_jk = psi4.core.JK.build_JK(wrong_basis, wfn.get_basisset("DF_BASIS_SCF"))
    wrong_jk.initialize()
    with pytest.raises(RuntimeError, match="basis functions does not match"):
        wfn.set_jk(wrong_jk)
    rhs[0].np[0, 0] = 0.01
    _check(wfn, rhs, _device_solve(wfn, rhs))

    # PE / finalized JK / zero preconditioner
    psi4.set_options({"pe": True})
    try:
        with pytest.raises(RuntimeError, match="external/PCM/DDX/PE"):
            _device_solve(wfn, rhs)
    finally:
        psi4.set_options({"pe": False})
    wfn.jk().finalize()
    with pytest.raises(RuntimeError, match="initialized JK plan"):
        _device_solve(wfn, rhs)

    # Symmetry & CPU XC rejected
    wfn_sym = _wavefunction("hf", symmetry="c2v")
    with pytest.raises(RuntimeError, match="C1 molecular symmetry"):
        _device_solve(wfn_sym, _rhs(wfn_sym, False, count=1))
    wfn_cpu_xc = _wavefunction("pbe0", gpu_xc=False)
    with pytest.raises(RuntimeError, match="CUEST_XC true before SCF"):
        _device_solve(wfn_cpu_xc, _rhs(wfn_cpu_xc, False, count=1))

    # Unstable SCF / negative curvature rejected
    wfn_u = _wavefunction("hf", unrestricted=True, directj=False, gridk=False, guess="core")
    with pytest.raises(RuntimeError, match="nonpositive curvature"):
        _device_solve(wfn_u, _rhs(wfn_u, True, count=1, mixed=False))
    assert not wfn_u.cphf_converged() and wfn_u.cphf_device_stats()["operator_calls"] > 0


@pytest.mark.parametrize("route", ["native", "einsums"])
def test_sapt_device_bridge(route, monkeypatch):
    """Neither SAPT route enters Python host CG when CUEST_DEVICE_CG is true."""
    import ast
    import importlib
    from pathlib import Path
    native = importlib.import_module("psi4.driver.procrouting.sapt.sapt_jk_terms")
    util = importlib.import_module("psi4.driver.procrouting.sapt.sapt_util")
    a = _wavefunction("hf")
    b = _wavefunction("svwn")
    ra, rb = _rhs(a, False, count=1, mixed=False)[0], _rhs(b, False, count=1, mixed=False)[0]
    expected = []
    for wfn, r in ((a, ra), (b, rb)):
        sol = wfn.cphf_solve([r], 1.e-10, 150, 0)[0]
        assert wfn.cphf_converged()
        expected.append(2.0 * sol.vector_dot(r))
    psi4.set_options({"cuest_device_cg": True})
    def forbidden(*args, **kwargs):
        raise AssertionError("SAPT fell back to Python host CG")
    monkeypatch.setattr(native.solvers, "cg_solver", forbidden)
    monkeypatch.setattr(native.solvers, "cg_solver_ein", forbidden)
    if route == "native":
        solve = native._sapt_cpscf_solve
        rhs = [ra, rb]
    else:
        path = Path(psi4.__file__).parent / "driver/procrouting/sapt/sapt_jk_terms_ein.py"
        tree = ast.parse(path.read_text())
        function = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_sapt_cpscf_solve")
        namespace = {
            "core": psi4.core, "np": np,
            "_without_vv10_response": util._without_vv10_response,
            "solve_device_sapt_response": util.solve_device_sapt_response,
        }
        exec(compile(ast.Module(body=[function], type_ignores=[]), str(path), "exec"), namespace)
        solve = namespace["_sapt_cpscf_solve"]
        rhs = [ra.np.copy(), rb.np.copy()]
    result = solve({"wfn_A": a, "wfn_B": b}, a.jk(), *rhs, 100, 1.e-9, sapt_jk_B=b.jk())
    matrices = result if route == "native" else [psi4.core.Matrix.from_array(m) for m in result]
    for wfn, r, sol in zip((a, b), (ra, rb), matrices):
        _check(wfn, [r], [sol])
    np.testing.assert_allclose([2.0 * x.vector_dot(r) for x, r in zip(matrices, (ra, rb))],
                               expected, atol=1.e-10, rtol=0)

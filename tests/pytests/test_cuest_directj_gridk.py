"""cuEST Direct-J (four-center Coulomb) and Grid-K (numerical-grid exchange) in cuESTJK.

Direct-J and Grid-K are checked against exact four-center AO integrals from
MintsHelper, never against another cuEST call. Coverage includes SCF densities and
signed, nonsymmetric densities of the kind SAPT and CPHF/CPKS hand to JK.
"""

import numpy as np
import pytest
import psi4

from addons import using

pytestmark = [pytest.mark.psi, pytest.mark.api, pytest.mark.quick, *using("cuest"), *using("cuda_cc8")]

WATER = """
O 0 0 0
H 0 1.4 1.0
H 0 -1.4 1.0
units bohr
symmetry c1
no_reorient
no_com
"""

# A dense, unpruned grid so the Grid-K quadrature error sits well under the tolerances.
GRID = {"dft_radial_points": 99, "dft_spherical_points": 590, "dft_pruning_scheme": "none"}

@pytest.fixture
def water():
    psi4.core.clean()
    psi4.core.clean_options()
    psi4.set_num_threads(2)
    mol = psi4.geometry(WATER)
    psi4.set_options({
        "basis": "cc-pvdz", "df_basis_scf": "cc-pvdz-jkfit", "scf_type": "df",
        "use_cuest": True, "cuest_mixed_precision": False, **GRID,
    })
    primary = psi4.core.BasisSet.build(mol, "ORBITAL", "cc-pvdz")
    aux = psi4.core.BasisSet.build(mol, "DF_BASIS_SCF", "", "JKFIT", "cc-pvdz")
    yield mol, primary, aux
    psi4.core.clean_options()


def _build_jk(primary, aux, operator=(1.0, 0.0, 0.0), do_j=True, do_k=True, name="cuESTJK"):
    """Build a JK for alpha / r + beta erf(omega r) / r."""
    jk = psi4.core.JK.build_JK(primary, aux)
    assert jk.name() == name
    jk.set_do_J(do_j)
    jk.set_do_K(do_k)
    jk.set_do_wK(do_k and operator[1] != 0)
    jk.set_omega_alpha(operator[0])
    jk.set_omega_beta(operator[1])
    jk.set_omega(operator[2])
    jk.initialize()
    return jk


@pytest.fixture
def make_jk(request):
    def build(*args, **kwargs):
        jk = _build_jk(*args, **kwargs)
        request.addfinalizer(jk.finalize)
        return jk

    return build


def _pairs(nbf, symmetric):
    """(C_left, C_right) factor pairs of rank 1, 4, 0 and 2; C_right is None when symmetric."""
    rng = np.random.default_rng(50250)
    return [(rng.normal(size=(nbf, rank)) / np.sqrt(nbf),
             None if symmetric else -rng.normal(size=(nbf, rank)) / np.sqrt(nbf))
            for rank in (1, 4, 0, 2)]


def _compute(jk, pairs):
    jk.C_clear()
    for left, right in pairs:
        jk.C_left_add(psi4.core.Matrix.from_array(left))
        if right is not None:
            jk.C_right_add(psi4.core.Matrix.from_array(right))
    jk.compute()
    return [m.np.copy() for m in jk.J()], [m.np.copy() for m in jk.K()]


def _density(left, right):
    return left @ (left if right is None else right).T


def _run_batches(primary, aux, batches, **kwargs):
    """Release this plan before a comparison initializes its next JK."""
    jk = _build_jk(primary, aux, **kwargs)
    try:
        return [_compute(jk, pairs) for pairs in batches]
    finally:
        jk.finalize()


COMPOSITES = ["DFJ+GRIDK", "DIRECTJ+GRIDK"]


@pytest.mark.parametrize("route", COMPOSITES)
@pytest.mark.parametrize("mode", ["grid_fit", "grid_raw"])
@pytest.mark.parametrize("do_j,do_k", [(True, True), (True, False), (False, True), (False, False)])
def test_cuest_composite_batch_parity(water, route, mode, do_j, do_k):
    """Reuse each JK for symmetric and signed nonsymmetric batches, including rank zero."""
    _, primary, aux = water
    psi4.set_options({"scf_type": route, "use_cuest": True, "cuest_k_build": mode})
    operator = (0.2, 0.6, 0.3)
    batches = [_pairs(primary.nbf(), sym) for sym in (True, False)]

    def run(name, aux):
        return _run_batches(primary, aux, batches, operator=operator, do_j=do_j, do_k=do_k, name=name)

    needs_df = route.startswith("DFJ") and do_j
    native = run(route, aux if needs_df else psi4.core.BasisSet.zero_ao_basis_set())
    psi4.set_options({"scf_type": "df", "use_cuest": True,
                      "cuest_j_build": "df" if route.startswith("DFJ") else "direct"})
    legacy = run("cuESTJK", aux)
    for actual, ref in zip(native, legacy):
        for tasked, got, want in zip((do_j, do_k), actual, ref):
            assert len(got) == len(want) == (len(batches[0]) if tasked else 0)
            np.testing.assert_allclose(got, want, atol=1.e-10, rtol=0)
    if do_k:
        signed_k = native[1][1][1]
        assert np.max(np.abs(signed_k - signed_k.T)) > 1.e-3


@pytest.mark.parametrize("route", COMPOSITES)
@pytest.mark.parametrize("method", ["hf", "pbe0", "wb97x", "lc-wpbe"])
def test_cuest_composite_scf_parity(water, route, method):
    mol, _, _ = water
    psi4.set_options({"scf_type": route, "save_jk": True, "e_convergence": 1.e-10,
                      "d_convergence": 1.e-8})
    # A broken basis name must never be resolved on the direct route.
    if route.startswith("DIRECTJ"):
        psi4.set_options({"df_basis_scf": "not-a-basis"})
    e, wfn = psi4.energy(method, molecule=mol, return_wfn=True)
    assert wfn.jk().name() == route
    del wfn
    psi4.core.clean()
    psi4.set_options({"scf_type": "df", "cuest_k_build": "grid_fit", "df_basis_scf": "cc-pvdz-jkfit",
                      "cuest_j_build": "df" if route.startswith("DFJ") else "direct"})
    ref, wfn = psi4.energy(method, molecule=mol, return_wfn=True)
    assert wfn.jk().name() == "cuESTJK"
    assert e == pytest.approx(ref, abs=1.e-9, rel=0)


@pytest.mark.parametrize("route", COMPOSITES)
def test_cuest_composite_derivative_guard(water, route):
    mol, _, _ = water
    psi4.set_options({"scf_type": route})
    with pytest.raises(RuntimeError, match="Analytic derivatives are not supported for cuEST composite JK"):
        psi4.gradient("hf", molecule=mol, dertype=1)


@pytest.mark.parametrize("route,opts,message", [
    (COMPOSITES[0], {"cuest_j_build": "direct"}, "CUEST_J_BUILD conflicts"),
    (COMPOSITES[1], {"cuest_j_build": "df"}, "CUEST_J_BUILD conflicts"),
    (COMPOSITES[0], {"cuest_k_build": "df"}, "CUEST_K_BUILD DF conflicts"),
    (COMPOSITES[1], {"incfock": True}, "does not support INCFOCK"),
])
def test_cuest_composite_conflict(water, route, opts, message):
    _, primary, aux = water
    psi4.set_options({"scf_type": route, **opts})
    with pytest.raises(RuntimeError, match=message):
        psi4.core.JK.build_JK(primary, aux)


@pytest.mark.parametrize("route,opts", [
    ("DFJ+GRIDK", {"scf_subtype": "jit_on"}),
    ("DF", {"cuest_j_build": "df", "scf_subtype": "jit_off"}),
    ("DIRECTJ+GRIDK", {"scf_subtype": "incore"}),
])
def test_cuest_rejects_misplaced_subtype(water, route, opts):
    _, primary, aux = water
    psi4.set_options(opts)
    with pytest.raises(RuntimeError, match="SCF_SUBTYPE="):
        psi4.core.JK.build(primary, aux=aux, jk_type=route)


@pytest.mark.parametrize("jit", ["jit_on", "jit_off"])
def test_directj_gridk_jit_with_sad_guess(water, jit):
    mol, _, _ = water
    psi4.set_options({"scf_type": "DIRECTJ+GRIDK", "guess": "sad", "sad_scf_type": "df",
                      "scf_subtype": jit, "save_jk": True})
    if jit == "jit_on":
        # The temporary cuEST DF route requires a spherical JKFIT basis.
        psi4.set_options({"basis_guess": "def2-svp", "df_basis_guess": "def2-universal-jkfit", "puream": True})
    energy, wfn = psi4.energy("hf", molecule=mol, return_wfn=True)
    assert wfn.jk().name() == "DIRECTJ+GRIDK"
    assert psi4.core.get_option("SCF", "SCF_SUBTYPE") == jit.upper()
    del wfn
    psi4.core.clean()
    psi4.set_options({"scf_subtype": "auto"})
    assert energy == pytest.approx(psi4.energy("hf", molecule=mol), abs=1.e-9, rel=0)


@pytest.mark.parametrize("symmetric", [True, False], ids=["sym", "nonsym"])
def test_cuest_directj_matches_four_center_coulomb(water, make_jk, symmetric):
    """Direct-J is the exact four-center J: no DF error, even for nonsymmetric D."""
    _, primary, aux = water
    psi4.set_options({"cuest_j_build": "direct", "ints_tolerance": 0.0})
    eri = np.asarray(psi4.core.MintsHelper(primary).ao_eri()).reshape((primary.nbf(),) * 4)
    pairs = _pairs(primary.nbf(), symmetric)
    coulomb, _ = _compute(make_jk(primary, aux, do_k=False), pairs)
    max_err = 0.0
    for (left, right), got in zip(pairs, coulomb):
        expected = np.einsum("pqrs,rs->pq", eri, _density(left, right))
        max_err = max(max_err, np.max(np.abs(got - expected)))
        np.testing.assert_allclose(got, expected, atol=1.e-10, rtol=0)
    np.testing.assert_array_equal(coulomb[2], 0)
    print(f"Direct-J {'sym' if symmetric else 'nonsym'} max|J - J_4c| = {max_err:.2e}")


# Worst |K - K_4c| allowed per Grid-K variant.
GRIDK_ATOL = {"grid_raw": 2.e-5, "grid": 2.e-5}


@pytest.mark.parametrize("k_build", ["grid_raw", "grid"])
@pytest.mark.parametrize("symmetric", [True, False], ids=["sym", "nonsym"])
@pytest.mark.parametrize("directj", [False, True], ids=["dfj", "directj"])
@pytest.mark.parametrize("operator", [
    (1.0, 0.0, 0.0),    # HF
    (0.25, 0.0, 0.0),   # global hybrid (PBE0)
    (0.0, 1.0, 0.3),    # pure long-range
    (0.2, 0.6, 0.3),    # range-separated hybrid
    (1.0, -1.0, 0.3),   # short-range only (HSE-like sign)
], ids=["hf", "hybrid", "lrc", "rsh", "srx"])
def test_cuest_gridk_matches_four_center_exchange(water, make_jk, operator, directj, symmetric, k_build):
    """Grid-K reproduces exact alpha K + beta wK; Direct-J alongside it stays exact."""
    _, primary, aux = water
    psi4.set_options({"cuest_k_build": k_build,
                      "cuest_j_build": "direct" if directj else "df", "ints_tolerance": 0.0})
    mints = psi4.core.MintsHelper(primary)
    eri = np.asarray(mints.ao_eri()).reshape((primary.nbf(),) * 4)
    operator_eri = operator[0] * eri
    if operator[1]:
        operator_eri = operator_eri + operator[1] * np.asarray(mints.ao_erf_eri(operator[2])).reshape(eri.shape)
    pairs = _pairs(primary.nbf(), symmetric)
    coulomb, exchange = _compute(make_jk(primary, aux, operator), pairs)
    max_err = 0.0
    for (left, right), got_j, got_k in zip(pairs, coulomb, exchange):
        density = _density(left, right)
        if directj:
            np.testing.assert_allclose(got_j, np.einsum("pqrs,rs->pq", eri, density), atol=1.e-10, rtol=0)
        expected = np.einsum("prqs,rs->pq", operator_eri, density)
        max_err = max(max_err, np.max(np.abs(got_k - expected)))
        # Grid-K carries a quadrature error, unlike DF-K's fitting error.
        np.testing.assert_allclose(got_k, expected, atol=GRIDK_ATOL[k_build], rtol=0)
        if symmetric:
            np.testing.assert_allclose(got_k, got_k.T, atol=1.e-12, rtol=0)
    np.testing.assert_array_equal(exchange[2], 0)
    if not symmetric:
        # The nonsymmetric kernel ran: K of a nonsymmetric D is itself nonsymmetric.
        assert np.max(np.abs(exchange[1] - exchange[1].T)) > 1.e-3
    print(f"{k_build} {operator} directj={directj} sym={symmetric} max|K - K_4c| = {max_err:.2e}")


@pytest.mark.parametrize("do_j,do_k", [(True, False), (False, True)], ids=["j_only", "k_only"])
def test_cuest_directj_gridk_single_task(water, make_jk, do_j, do_k):
    """J-only and K-only builds under Direct-J + Grid-K need only one of the two plans."""
    _, primary, aux = water
    psi4.set_options({"cuest_k_build": "grid", "cuest_j_build": "direct", "ints_tolerance": 0.0})
    eri = np.asarray(psi4.core.MintsHelper(primary).ao_eri()).reshape((primary.nbf(),) * 4)
    pairs = _pairs(primary.nbf(), False)
    coulomb, exchange = _compute(make_jk(primary, aux, do_j=do_j, do_k=do_k), pairs)
    active = coulomb if do_j else exchange
    assert len(active) == len(pairs)
    for (left, right), got in zip(pairs, active):
        density = _density(left, right)
        if do_j:
            np.testing.assert_allclose(got, np.einsum("pqrs,rs->pq", eri, density), atol=1.e-10, rtol=0)
        if do_k:
            np.testing.assert_allclose(got, np.einsum("prqs,rs->pq", eri, density), atol=GRIDK_ATOL["grid"], rtol=0)


# Worst |E - E(PK)| allowed per Grid-K variant, in Eh.
SCF_ATOL = {"grid_raw": 1.e-5, "grid": 1.e-5}


# Reference energies are CPU SCF_TYPE PK on the same geometry and basis.
@pytest.mark.parametrize("k_build", ["grid_raw", "grid"])
@pytest.mark.parametrize("method,reference", [
    ("hf", "rhf"), ("hf", "uhf"), ("pbe0", "rks"), ("wb97x", "rks"),
])
def test_cuest_directj_gridk_scf_energy(water, method, reference, k_build):
    """Direct-J + Grid-K SCF reproduces the exact-integral (PK) CPU energy."""
    mol, primary, aux = water
    if reference == "uhf":
        mol.set_molecular_charge(1)
        mol.set_multiplicity(2)
    psi4.set_options({"reference": reference, "d_convergence": 1.e-8, "e_convergence": 1.e-10})

    psi4.set_options({"use_cuest": False, "scf_type": "pk"})
    e_ref = psi4.energy(method, molecule=mol)

    psi4.core.clean()
    psi4.set_options({"use_cuest": True, "scf_type": "df", "cuest_j_build": "direct", "cuest_k_build": k_build})
    e_gpu, wfn = psi4.energy(method, molecule=mol, return_wfn=True)

    print(f"{method}/{reference} {k_build}: E(Direct-J+Grid-K) - E(PK) = {e_gpu - e_ref:+.3e} Eh")
    assert abs(e_gpu - e_ref) < SCF_ATOL[k_build]


def test_cuest_automatic_scf_grid_alias(water):
    """Without an explicit SCF_TYPE the energy driver must select cuESTJK, with GRID fitted."""
    mol, primary, aux = water
    psi4.set_options({"cuest_j_build": "direct", "cuest_k_build": "grid"})
    energies = {}
    for selector in ("grid", "grid_fit", "grid_raw"):
        psi4.core.clean()
        psi4.core.clean_options()
        psi4.set_options({"basis": "cc-pvdz", "use_cuest": True, "cuest_j_build": "direct",
                          "cuest_k_build": selector, "save_jk": True, "dft_grid_name": "sg1",
                          "cuest_mixed_precision": False, "e_convergence": 1.e-10})
        assert not psi4.core.has_global_option_changed("SCF_TYPE")
        energies[selector], wfn = psi4.energy("hf", molecule=mol, return_wfn=True)
        assert wfn.jk().name() == "cuESTJK"
        del wfn
    assert abs(energies["grid"] - energies["grid_fit"]) < 1.e-10
    assert abs(energies["grid"] - energies["grid_raw"]) > 1.e-8


def test_cuest_directj_gridk_ignores_auxiliary_basis(water):
    """With both direct modes no DF plan is built: the auxiliary basis cannot affect the energy."""
    mol, _, _ = water
    psi4.set_options({"cuest_k_build": "grid", "cuest_j_build": "direct"})
    energies = {}
    for df_basis in ("cc-pvdz-jkfit", "def2-universal-jkfit"):
        psi4.core.clean()
        psi4.set_options({"df_basis_scf": df_basis})
        energies[df_basis] = psi4.energy("hf", molecule=mol)
    assert energies["cc-pvdz-jkfit"] == pytest.approx(energies["def2-universal-jkfit"], abs=1.e-10)


@pytest.mark.parametrize("jit", ["auto", "jit_on", "jit_off"])
def test_cuest_directj_kernel_policy(water, make_jk, jit):
    _, primary, aux = water
    psi4.set_options({"cuest_j_build": "direct", "scf_subtype": jit,
                      "cuest_directj_density_threshold": 0.0})
    eri = np.asarray(psi4.core.MintsHelper(primary).ao_eri()).reshape((primary.nbf(),) * 4)
    pairs = _pairs(primary.nbf(), True)
    j, k = _compute(make_jk(primary, aux), pairs)  # mixed Direct-J + default DF-K
    np.testing.assert_allclose(j[0], np.einsum("pqrs,rs->pq", eri, _density(*pairs[0])), atol=1.e-10, rtol=0)
    # This K is deliberately DF, not four-center. Contract the fitted integrals
    # independently so the reference tests the chosen algorithm, not its fitting error.
    mints = psi4.core.MintsHelper(primary)
    zero = psi4.core.BasisSet.zero_ao_basis_set()
    three = np.asarray(mints.ao_eri(aux, zero, primary, primary)).reshape(aux.nbf(), primary.nbf(), primary.nbf())
    metric = np.asarray(mints.ao_eri(aux, zero, aux, zero)).reshape(aux.nbf(), aux.nbf())
    occupied = np.einsum("Ppr,ri->Ppi", three, pairs[0][0])
    k_df = np.einsum("Ppi,PQ,Qqi->pq", occupied, np.linalg.pinv(metric), occupied, optimize=True)
    np.testing.assert_allclose(k[0], k_df, atol=1.e-9, rtol=0)


@pytest.mark.parametrize("grid", [{"dft_grid_name": "sg0"},
                                  {"dft_radial_scheme": "em", "dft_pruning_scheme": "robust"}])
def test_cuest_gridk_pruned_exchange(water, make_jk, grid):
    """Check the cuEST shell ordering against analytic exchange, not a second copy of the grid."""
    _, primary, aux = water
    psi4.set_options({"cuest_k_build": "grid_fit", "cuest_gridk_collocation_threshold": 1.e-16,
                      "cuest_gridk_fit_ortho_cutoff": 1.e-7, "cuest_gridk_fit_cutoff": 1.e-3, **grid})
    eri = np.asarray(psi4.core.MintsHelper(primary).ao_eri()).reshape((primary.nbf(),) * 4)
    pairs = _pairs(primary.nbf(), True)
    _, k = _compute(make_jk(primary, aux, do_j=False), pairs)
    np.testing.assert_allclose(k[1], np.einsum("prqs,rs->pq", eri, _density(*pairs[1])), atol=5.e-4, rtol=0)


@pytest.mark.parametrize("option,selection", [
    ("cuest_gridk_collocation_threshold", {"cuest_k_build": "grid"}),
    ("cuest_directj_density_threshold", {"cuest_j_build": "direct"}),
])
def test_cuest_rejects_negative_screening(water, make_jk, option, selection):
    _, primary, aux = water
    psi4.set_options({option: -1.0, **selection})
    with pytest.raises(RuntimeError, match=option.upper() + " must be nonnegative"):
        make_jk(primary, aux)


@pytest.mark.parametrize("option,value,message", [
    ("cuest_j_build", "direct", "Analytic Coulomb gradients with CUEST_J_BUILD DIRECT"),
    ("cuest_k_build", "grid", "Analytic exchange gradients with CUEST_K_BUILD GRID"),
    ("cuest_k_build", "grid_fit", "Analytic exchange gradients with CUEST_K_BUILD GRID"),
])
def test_cuest_directj_gridk_gradient_refused(water, option, value, message):
    """No analytic gradient exists for either mode; refuse instead of returning a DF gradient."""
    mol, primary, aux = water
    psi4.set_options({option: value})
    with pytest.raises(RuntimeError, match=message):
        psi4.gradient("hf", molecule=mol)


@pytest.mark.parametrize("budget", [0, -1])
def test_cuest_gridk_rejects_nonpositive_workspace(water, make_jk, budget):
    _, primary, aux = water
    psi4.set_options({"cuest_k_build": "grid", "cuest_gridk_workspace_mb": budget})
    with pytest.raises(RuntimeError, match="CUEST_GRIDK_WORKSPACE_MB must be positive"):
        make_jk(primary, aux)


@pytest.mark.parametrize("option,value,message", [
    ("cuest_gridk_fit_ortho_cutoff", 0.0, "CUEST_GRIDK_FIT_ORTHO_CUTOFF must be positive"),
    ("cuest_gridk_fit_cutoff", 0.0, "CUEST_GRIDK_FIT_CUTOFF must be in"),
    ("cuest_gridk_fit_cutoff", 1.0, "CUEST_GRIDK_FIT_CUTOFF must be in"),
])
def test_cuest_gridk_rejects_bad_fit_cutoffs(water, make_jk, option, value, message):
    _, primary, aux = water
    psi4.set_options({"cuest_k_build": "grid_fit", option: value})
    with pytest.raises(RuntimeError, match=message):
        make_jk(primary, aux)


def test_cuest_gridk_fit_cutoff_independent_of_s_tolerance(water):
    _, primary, aux = water
    # Force a visible rank difference on a small basis. Keep the input density
    # fixed so that a change in SCF orbitals cannot explain the difference in K.
    psi4.set_options({"cuest_k_build": "grid", "s_tolerance": 0.1})
    pairs = _pairs(primary.nbf(), True)[:1]

    def fitted_k():
        _, exchange = _run_batches(primary, aux, [pairs], do_j=False)[0]
        return exchange[0]

    assert psi4.core.get_global_option("CUEST_GRIDK_FIT_ORTHO_CUTOFF") == 1.e-7
    default = fitted_k()
    psi4.set_options({"cuest_gridk_fit_ortho_cutoff": 1.e-7})
    np.testing.assert_allclose(fitted_k(), default, atol=1.e-11, rtol=0)
    psi4.set_options({"cuest_gridk_fit_ortho_cutoff": 0.1})
    assert np.max(np.abs(fitted_k() - default)) > 1.e-6


def test_cuest_gridk_workspace_does_not_change_result(water):
    """The scratch budget only changes tiling inside cuEST, never K."""
    _, primary, aux = water
    pairs = _pairs(primary.nbf(), False)
    results = []
    for budget in (16, 256):
        psi4.set_options({"cuest_k_build": "grid", "cuest_gridk_workspace_mb": budget})
        results.extend(_run_batches(primary, aux, [pairs]))
    for small, large in zip(results[0][0] + results[0][1], results[1][0] + results[1][1]):
        np.testing.assert_allclose(small, large, atol=1.e-12, rtol=0)


@pytest.mark.parametrize("route,name", [("dfj+gridk", "DFJ+GRIDK"), ("df", "cuESTJK")])
@pytest.mark.parametrize("operator", [(1.0, 0.0, 0.0), (0.2, 0.6, 0.3)])
def test_cuest_dfj_ints_direct_parity(water, route, name, operator):
    """Integral-direct 3-center DF-J matches stored DF-J across symmetric and nonsymmetric batches."""
    _, primary, aux = water
    batches = [_pairs(primary.nbf(), sym) for sym in (True, False)]
    out = {}
    for direct in (False, True):
        psi4.set_options({
            "scf_type": route, "use_cuest": True, "cuest_j_build": "df", "cuest_k_build": "grid_fit",
            "cuest_ints_direct": direct,
        })
        out[direct] = _run_batches(primary, aux, batches, operator=operator, do_j=True, do_k=True, name=name)
    for (j_stored, k_stored), (j_direct, k_direct) in zip(out[False], out[True]):
        for a, b in zip(j_stored, j_direct):
            np.testing.assert_allclose(b, a, atol=1.e-11, rtol=0)
        for a, b in zip(k_stored, k_direct):
            np.testing.assert_allclose(b, a, atol=1.e-11, rtol=0)


@pytest.mark.parametrize("method,opts", [
    ("hf", {"scf_type": "dfj+gridk", "cuest_k_build": "grid_fit"}),
    ("hf", {"scf_type": "df", "cuest_j_build": "df", "cuest_k_build": "df"}),
    ("pbe", {"scf_type": "df", "cuest_j_build": "df", "cuest_k_build": "df"}),
])
def test_cuest_ints_direct_scf_parity_and_dfk_guard(water, method, opts):
    """CUEST_INTS_DIRECT works for DFJ+GridK and pure DFT, and never breaks DF-K."""
    mol, _, _ = water
    energies = {}
    for direct in (False, True):
        psi4.core.clean()
        psi4.set_options({**opts, "use_cuest": True, "cuest_ints_direct": direct,
                          "cuest_mixed_precision": False, "e_convergence": 1.e-10, "d_convergence": 1.e-10})
        energies[direct] = psi4.energy(method, molecule=mol)
    assert energies[True] == pytest.approx(energies[False], abs=1.e-10)

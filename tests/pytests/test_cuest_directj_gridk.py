"""SCF_TYPE DFJ+GRIDK and DIRECTJ+GRIDK: cuEST Coulomb with numerical-grid exchange.

J and K are checked against AO integrals from MintsHelper and energies against CPU
SCF, never against another cuEST route. Coverage includes the signed, nonsymmetric
densities that SAPT and CPHF/CPKS hand to JK.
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

ROUTES = ["DFJ+GRIDK", "DIRECTJ+GRIDK"]

# A dense, unpruned grid so the Grid-K quadrature error sits well under the tolerances.
GRID = {"dft_radial_points": 99, "dft_spherical_points": 590, "dft_pruning_scheme": "none",
        "dft_nuclear_scheme": "stratmann"}

J_ATOL = 1.e-10
K_ATOL = 2.e-5  # quadrature error of Grid-K on GRID, fitted or not


@pytest.fixture
def water():
    psi4.core.clean()
    psi4.core.clean_options()
    psi4.set_num_threads(2)
    mol = psi4.geometry(WATER)
    psi4.set_options({
        "basis": "cc-pvdz", "df_basis_scf": "cc-pvdz-jkfit", "scf_type": "directj+gridk",
        "use_cuest": True, "cuest_mixed_precision": False, "ints_tolerance": 0.0, **GRID,
    })
    primary = psi4.core.BasisSet.build(mol, "ORBITAL", "cc-pvdz")
    aux = psi4.core.BasisSet.build(mol, "DF_BASIS_SCF", "", "JKFIT", "cc-pvdz")
    yield mol, primary, aux
    psi4.core.clean_options()


def _factors(nbf, symmetric):
    """(C_left, C_right) factor pairs of rank 1, 4, 0 and 2; C_right is None when symmetric."""
    rng = np.random.default_rng(50250)
    return [(rng.normal(size=(nbf, rank)) / np.sqrt(nbf),
             None if symmetric else -rng.normal(size=(nbf, rank)) / np.sqrt(nbf))
            for rank in (1, 4, 0, 2)]


def _density(left, right):
    return left @ (left if right is None else right).T


def _build(primary, aux, batches, operator=(1.0, 0.0, 0.0), do_j=True, do_k=True):
    """J and K of each batch from one JK of the current SCF_TYPE, for alpha / r + beta erf(omega r) / r."""
    jk = psi4.core.JK.build_JK(primary, aux)
    assert jk.name() == psi4.core.get_global_option("SCF_TYPE")
    jk.set_do_J(do_j)
    jk.set_do_K(do_k)
    jk.set_do_wK(do_k and operator[1] != 0)
    jk.set_omega_alpha(operator[0])
    jk.set_omega_beta(operator[1])
    jk.set_omega(operator[2])
    jk.initialize()
    try:
        results = []
        for factors in batches:
            jk.C_clear()
            for left, right in factors:
                jk.C_left_add(psi4.core.Matrix.from_array(left))
                if right is not None:
                    jk.C_right_add(psi4.core.Matrix.from_array(right))
            jk.compute()
            results.append(([m.np.copy() for m in jk.J()], [m.np.copy() for m in jk.K()]))
        return results
    finally:
        jk.finalize()


def _eri(primary, operator=(1.0, 0.0, 0.0)):
    mints = psi4.core.MintsHelper(primary)
    eri = operator[0] * np.asarray(mints.ao_eri())
    if operator[1]:
        eri = eri + operator[1] * np.asarray(mints.ao_erf_eri(operator[2]))
    return eri.reshape((primary.nbf(),) * 4)


def _expected_j(route, primary, aux, density):
    """Four-center J, or the density-fitted one of the DFJ route."""
    if route.startswith("DIRECTJ"):
        return np.einsum("pqrs,rs->pq", _eri(primary), density)
    mints = psi4.core.MintsHelper(primary)
    zero = psi4.core.BasisSet.zero_ao_basis_set()
    three = np.asarray(mints.ao_eri(aux, zero, primary, primary)).reshape(aux.nbf(), primary.nbf(), primary.nbf())
    metric = np.asarray(mints.ao_eri(aux, zero, aux, zero)).reshape(aux.nbf(), aux.nbf())
    return np.einsum("P,Ppq->pq", np.linalg.solve(metric, np.einsum("Prs,rs->P", three, density)), three)


@pytest.mark.parametrize("fit", [True, False], ids=["fit", "raw"])
@pytest.mark.parametrize("route", ROUTES)
@pytest.mark.parametrize("operator", [
    (1.0, 0.0, 0.0),    # HF
    (0.25, 0.0, 0.0),   # global hybrid (PBE0)
    (0.0, 1.0, 0.3),    # pure long-range
    (0.2, 0.6, 0.3),    # range-separated hybrid
    (1.0, -1.0, 0.3),   # short-range only (HSE-like sign)
], ids=["hf", "hybrid", "lrc", "rsh", "srx"])
def test_matrices_match_cpu_integrals(water, route, operator, fit):
    """One JK, reused for symmetric and signed nonsymmetric batches, including rank zero."""
    _, primary, aux = water
    psi4.set_options({"scf_type": route, "cuest_gridk_fit": fit})
    batches = [_factors(primary.nbf(), symmetric) for symmetric in (True, False)]
    operator_eri = _eri(primary, operator)
    for factors, (coulomb, exchange) in zip(batches, _build(primary, aux, batches, operator)):
        assert len(coulomb) == len(exchange) == len(factors)
        for (left, right), got_j, got_k in zip(factors, coulomb, exchange):
            density = _density(left, right)
            np.testing.assert_allclose(got_j, _expected_j(route, primary, aux, density), atol=J_ATOL, rtol=0)
            np.testing.assert_allclose(got_k, np.einsum("prqs,rs->pq", operator_eri, density), atol=K_ATOL, rtol=0)
        np.testing.assert_array_equal(coulomb[2], 0)
        np.testing.assert_array_equal(exchange[2], 0)
    # The nonsymmetric kernel ran: K of a nonsymmetric D is itself nonsymmetric.
    assert np.max(np.abs(exchange[1] - exchange[1].T)) > 1.e-3


@pytest.mark.parametrize("route", ROUTES)
@pytest.mark.parametrize("do_j,do_k", [(True, False), (False, True), (False, False)])
def test_single_tasks(water, route, do_j, do_k):
    """Only the requested plans are built: the fitting basis is needed for a DFJ Coulomb task alone."""
    _, primary, aux = water
    psi4.set_options({"scf_type": route})
    factors = _factors(primary.nbf(), False)
    needs_aux = do_j and route.startswith("DFJ")
    given = aux if needs_aux else psi4.core.BasisSet.zero_ao_basis_set()
    (coulomb, exchange), = _build(primary, given, [factors], do_j=do_j, do_k=do_k)
    assert (len(coulomb), len(exchange)) == (len(factors) * do_j, len(factors) * do_k)
    density = _density(*factors[1])
    if do_j:
        np.testing.assert_allclose(coulomb[1], _expected_j(route, primary, aux, density), atol=J_ATOL, rtol=0)
    if do_k:
        np.testing.assert_allclose(exchange[1], np.einsum("prqs,rs->pq", _eri(primary), density), atol=K_ATOL, rtol=0)


# DFDIRJ+LINK pairs the same density-fitted J with four-center K, but has no range separation.
@pytest.mark.parametrize("route,cpu_type,method,reference", [
    ("DIRECTJ+GRIDK", "PK", "hf", "rhf"),
    ("DIRECTJ+GRIDK", "PK", "hf", "uhf"),
    ("DIRECTJ+GRIDK", "PK", "pbe0", "rks"),
    ("DIRECTJ+GRIDK", "PK", "b3lyp", "rks"),
    ("DIRECTJ+GRIDK", "PK", "wb97x", "rks"),
    ("DIRECTJ+GRIDK", "PK", "wb97x", "uks"),
    ("DIRECTJ+GRIDK", "PK", "lc-wpbe", "rks"),
    ("DFJ+GRIDK", "DFDIRJ+LINK", "hf", "rhf"),
    ("DFJ+GRIDK", "DFDIRJ+LINK", "hf", "uhf"),
    ("DFJ+GRIDK", "DFDIRJ+LINK", "pbe0", "rks"),
    ("DFJ+GRIDK", "DFDIRJ+LINK", "b3lyp", "rks"),
])
@pytest.mark.parametrize("fit", [True, False], ids=["fit", "raw"])
def test_scf_energy_matches_cpu(water, route, cpu_type, method, reference, fit):
    mol, _, _ = water
    if reference.startswith("u"):
        mol.set_molecular_charge(1)
        mol.set_multiplicity(2)
    psi4.set_options({"reference": reference, "d_convergence": 1.e-8, "e_convergence": 1.e-10,
                      "ints_tolerance": 1.e-12, "save_jk": True})

    psi4.set_options({"use_cuest": False, "scf_type": cpu_type})
    cpu = psi4.energy(method, molecule=mol)
    psi4.core.clean()

    psi4.set_options({"use_cuest": True, "scf_type": route, "cuest_gridk_fit": fit})
    if route.startswith("DIRECTJ"):
        # The four-center route must never look up a fitting basis.
        psi4.set_options({"df_basis_scf": "not-a-basis"})
    gpu, wfn = psi4.energy(method, molecule=mol, return_wfn=True)
    assert wfn.jk().name() == route
    print(f"{route} {method}/{reference} fit={fit}: E(cuEST) - E({cpu_type}) = {gpu - cpu:+.3e} Eh")
    assert abs(gpu - cpu) < 1.e-7


@pytest.mark.parametrize("scf_type", ["DF", "MEM_DF", "DISK_DF"])
def test_df_still_selects_cuestjk(water, scf_type):
    """Grid exchange is opt-in through SCF_TYPE; USE_CUEST with DF keeps density-fitted J and K."""
    _, primary, aux = water
    psi4.set_options({"scf_type": scf_type})
    assert psi4.core.JK.build(primary, aux=aux).name() == "cuESTJK"


@pytest.mark.parametrize("guess", ["sad", "cast"])
@pytest.mark.parametrize("jit", ["jit_on", "jit_off"])
def test_jit_choice(water, jit, guess):
    """SCF_SUBTYPE picks Direct-J kernels, survives the guess, and does not change the energy."""
    mol, _, _ = water
    psi4.set_options({"guess": "sad", "sad_scf_type": "df", "scf_subtype": jit, "ints_tolerance": 1.e-12})
    if guess == "cast":
        # The preliminary SCF is density-fitted, which needs a spherical JKFIT basis.
        psi4.set_options({"basis_guess": "def2-svp", "df_basis_guess": "def2-universal-jkfit", "puream": True})
    energy = psi4.energy("hf", molecule=mol)
    assert psi4.core.get_option("SCF", "SCF_SUBTYPE") == jit.upper()
    psi4.core.clean()
    psi4.set_options({"scf_subtype": "auto"})
    assert energy == pytest.approx(psi4.energy("hf", molecule=mol), abs=1.e-8, rel=0)


@pytest.mark.parametrize("grid", [
    {"dft_grid_name": "sg0"},
    {"dft_radial_scheme": "treutler", "dft_pruning_scheme": "robust"},
    {"dft_radial_scheme": "em", "dft_pruning_scheme": "robust"},
], ids=["sg0", "treutler-robust", "em-robust"])
def test_pruned_exchange_grids(water, grid):
    """Pruned grids put their angular points on the right shells."""
    _, primary, aux = water
    psi4.set_options(grid)
    factors = _factors(primary.nbf(), True)
    (_, exchange), = _build(primary, aux, [factors], do_j=False)
    np.testing.assert_allclose(exchange[1], np.einsum("prqs,rs->pq", _eri(primary), _density(*factors[1])),
                               atol=5.e-4, rtol=0)


def test_fit_cutoff_is_independent_of_s_tolerance(water):
    _, primary, aux = water
    # Force a visible rank difference on a small basis at a fixed input density.
    psi4.set_options({"s_tolerance": 0.1})
    factors = _factors(primary.nbf(), True)[:1]

    def fitted_k():
        return _build(primary, aux, [factors], do_j=False)[0][1][0]

    default = fitted_k()
    psi4.set_options({"cuest_gridk_fit_ortho_cutoff": 1.e-7})
    np.testing.assert_allclose(fitted_k(), default, atol=1.e-11, rtol=0)
    psi4.set_options({"cuest_gridk_fit_ortho_cutoff": 0.1})
    assert np.max(np.abs(fitted_k() - default)) > 1.e-6


def test_workspace_does_not_change_result(water):
    """The scratch budget only changes tiling inside cuEST."""
    _, primary, aux = water
    exchange = []
    for budget in (16, 256):
        psi4.set_options({"cuest_gridk_workspace_mb": budget})
        exchange.append(_build(primary, aux, [_factors(primary.nbf(), False)], do_j=False)[0][1])
    for small, large in zip(*exchange):
        np.testing.assert_allclose(small, large, atol=1.e-12, rtol=0)


@pytest.mark.parametrize("options,message", [
    ({"cuest_gridk_collocation_threshold": -1.0}, "CUEST_GRIDK_COLLOCATION_THRESHOLD must be nonnegative"),
    ({"cuest_directj_density_threshold": -1.0}, "CUEST_DIRECTJ_DENSITY_THRESHOLD must be nonnegative"),
    ({"cuest_gridk_workspace_mb": 0}, "CUEST_GRIDK_WORKSPACE_MB must be positive"),
    ({"cuest_gridk_fit_ortho_cutoff": 0.0}, "CUEST_GRIDK_FIT_ORTHO_CUTOFF must be positive"),
    ({"cuest_gridk_fit_cutoff": 0.0}, "CUEST_GRIDK_FIT_CUTOFF must be in"),
    ({"cuest_gridk_fit_cutoff": 1.0}, "CUEST_GRIDK_FIT_CUTOFF must be in"),
    ({"incfock": True}, "does not support INCFOCK"),
    ({"scf_subtype": "incore"}, "SCF_SUBTYPE=INCORE is a CPU storage choice"),
    ({"scf_type": "dfj+gridk", "scf_subtype": "jit_on"}, "JIT_ON requires cuEST Direct-J"),
    ({"scf_type": "df", "scf_subtype": "jit_off"}, "JIT_OFF requires cuEST Direct-J"),
])
def test_rejected_options(water, options, message):
    _, primary, aux = water
    psi4.set_options(options)
    with pytest.raises(RuntimeError, match=message):
        psi4.core.JK.build_JK(primary, aux).initialize()


@pytest.mark.parametrize("route", ROUTES)
@pytest.mark.parametrize("derivative", [psi4.gradient, psi4.hessian])
def test_analytic_derivatives_are_refused(water, route, derivative):
    mol, _, _ = water
    psi4.set_options({"scf_type": route, "ints_tolerance": 1.e-12})
    with pytest.raises(Exception, match="Analytic derivatives are not supported for cuEST composite JK"):
        derivative("hf", molecule=mol, dertype=1 if derivative is psi4.gradient else 2)

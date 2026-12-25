import numpy as np
import pytest

import psi4


pytestmark = [pytest.mark.psi, pytest.mark.api, pytest.mark.quick]

SHELL_ARRAYS = ("MBIS SHELL COUNTS", "MBIS SHELL POPULATIONS", "MBIS SHELL WIDTHS")
GEOMETRIES = {
    "water": "0 1\nO\nH 1 1.0\nH 1 1.0 2 104.5",
    "oxygen": "0 3\nO 0 0 0",
    "ghost": "0 1\nHe 0 0 0\n@He 0 0 3",
}
MBIS_OPTIONS = {
    "mbis_radial_points": 99,
    "mbis_spherical_points": 350,
    "mbis_pruning_scheme": "robust",
    "mbis_d_convergence": 1e-8,
}


@pytest.fixture(scope="module")
def scf_cache():
    return {}


def _scf(species):
    mol = psi4.geometry(GEOMETRIES[species] + "\nsymmetry c1\nno_reorient\nno_com")
    psi4.set_options({
        "basis": "cc-pvdz",
        "reference": "uhf" if species == "oxygen" else "rhf",
        "scf_type": "df",
        "e_convergence": 1e-10,
        "d_convergence": 1e-8,
    })
    wfn = psi4.energy("hf", molecule=mol, return_wfn=True)[1]
    return wfn, wfn.Da().clone(), wfn.Db().clone(), mol.molecular_charge()


def _restore(wfn, Da, Db, charge):
    # Tests mutate the shared wavefunction; put back everything MBIS reads or writes.
    wfn.Da().copy(Da)
    wfn.Db().copy(Db)
    wfn.molecule().set_molecular_charge(charge)
    for name in list(wfn.scalar_variables()):
        if name.startswith("MBIS"):
            wfn.del_scalar_variable(name)
    for name in list(wfn.array_variables()):
        if name.startswith("MBIS"):
            wfn.del_array_variable(name)


@pytest.fixture
def mbis_wfn(request, scf_cache):
    """One SCF per species per module; each test gets restored density, charge and no MBIS state."""
    species = getattr(request, "param", "water")
    if species not in scf_cache:
        scf_cache[species] = _scf(species)
    wfn, *saved = scf_cache[species]
    _restore(wfn, *saved)
    psi4.set_options(MBIS_OPTIONS)
    yield wfn
    _restore(wfn, *saved)


@pytest.mark.parametrize("mbis_wfn", ["water", "oxygen"], indirect=True)
def test_mbis_shell_snapshot(mbis_wfn):
    wfn = mbis_wfn
    psi4.oeprop(wfn, "MBIS_CHARGES")
    counts, populations, widths = [wfn.array_variable(name).np for name in SHELL_ARRAYS]
    mol = wfn.molecule()
    nat = mol.natom()
    assert counts.shape == (nat, 1)
    assert populations.shape == widths.shape == (nat, 7)
    np.testing.assert_array_equal(counts[:, 0], [2, 1, 1] if nat == 3 else [2])
    for a, count in enumerate(counts[:, 0].astype(int)):
        for array in (populations, widths):
            assert np.all(np.isfinite(array[a, :count]))
            assert np.all(array[a, :count] > 0)
            np.testing.assert_array_equal(array[a, count:], 0)
        assert widths[a, count - 1] == wfn.array_variable("MBIS VALENCE WIDTHS").np[a, 0]
        assert -populations[a, count - 1] == wfn.array_variable("MBIS VALENCE CHARGES").np[a, 0]
    assert wfn.scalar_variable("MBIS CONVERGED") == 1
    assert 0 < wfn.scalar_variable("MBIS ITERATIONS") < 500
    assert 0 <= wfn.scalar_variable("MBIS DENSITY RESIDUAL") < 1e-8
    np.testing.assert_allclose(populations.sum(), wfn.scalar_variable("MBIS GRID ELECTRONS"), atol=1e-10)
    charges = wfn.array_variable("MBIS CHARGES").np
    np.testing.assert_allclose(
        populations.sum(axis=1), [mol.Z(a) - charges[a, 0] for a in range(nat)], atol=1e-6, rtol=0
    )

    # Independently sample the exported model, not a second implementation of its iteration.
    grid = psi4.core.DFTGrid.build(
        mol, wfn.basisset(),
        {"DFT_RADIAL_POINTS": 99, "DFT_SPHERICAL_POINTS": 350},
        {"DFT_PRUNING_SCHEME": "ROBUST"},
    )
    points = psi4.core.UKSFunctions(wfn.basisset(), grid.max_points(), grid.max_functions())
    points.set_pointers(wfn.Da_subset("AO"), wfn.Db_subset("AO"))
    reconstructed_pop = np.zeros(nat)
    reconstructed_dipoles = np.zeros((nat, 3))
    electrons = 0.0
    for block in grid.blocks():
        points.compute_points(block)
        n = block.npoints()
        rho = points.point_values()["RHO_A"].np[:n] + points.point_values()["RHO_B"].np[:n]
        xyz = np.column_stack((block.x().np, block.y().np, block.z().np))
        displacement = xyz[None, :, :] - mol.geometry().np[:, None, :]
        distance = np.linalg.norm(displacement, axis=2)
        proatoms = np.zeros((nat, n))
        for a, count in enumerate(counts[:, 0].astype(int)):
            sigma = widths[a, :count, None]
            proatoms[a] = np.sum(
                populations[a, :count, None] * np.exp(-distance[a] / sigma) / (8 * np.pi * sigma**3), axis=0
            )
        weights = proatoms / proatoms.sum(axis=0)
        np.testing.assert_allclose(weights.sum(axis=0), 1, atol=1e-14, rtol=0)
        atomic_electrons = weights * (block.w().np * rho)
        electrons += np.dot(block.w().np, rho)
        reconstructed_pop += atomic_electrons.sum(axis=1)
        reconstructed_dipoles -= np.einsum("ap,apx->ax", atomic_electrons, displacement)
    np.testing.assert_allclose(electrons, wfn.scalar_variable("MBIS GRID ELECTRONS"), atol=1e-10, rtol=0)
    np.testing.assert_allclose(
        np.array([mol.Z(a) for a in range(nat)]) - reconstructed_pop, charges[:, 0], atol=1e-10, rtol=0
    )
    np.testing.assert_allclose(
        reconstructed_dipoles, wfn.array_variable("MBIS DIPOLES").np, atol=1e-10, rtol=0
    )

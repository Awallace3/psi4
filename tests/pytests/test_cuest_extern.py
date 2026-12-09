"""External potentials with USE_CUEST.

Point charges go through cuEST's one-electron potential plan (the same call that builds the
nuclear attraction), so their matrix must match Libint's PotentialInt. Diffuse (Gaussian)
external charges have no cuEST path yet: they keep running on the CPU and print a warning.
"""

import numpy as np
import pytest
import psi4

from addons import uusing

pytestmark = [pytest.mark.psi, pytest.mark.api, pytest.mark.quick]

_POINTS = [[-0.5, 1.0, 1.0, 0.0], [0.5, 0.0, 1.0, 3.0], [7.7, 0.0, 4.0, 1.0], [-7.7, 3.0, 1.0, -4.0]]
_DIFFUSE = [[-0.5, 1.0, 1.0, 0.0, 0.8], [0.5, 0.0, 4.0, 0.0, 0.7]]
_WARNING = "diffuse (Gaussian)"


def _water():
    psi4.set_num_threads(2)
    # Cartesian: the driver refuses external potentials on Z-matrix molecules
    mol = psi4.geometry("""
        O  0.000000  0.000000  0.117790
        H  0.000000  0.758940 -0.471161
        H  0.000000 -0.758940 -0.471161
        symmetry c1
        no_com
        no_reorient
    """)
    psi4.set_options({"basis": "aug-cc-pvdz", "df_basis_scf": "aug-cc-pvdz-jkfit", "scf_type": "df",
                      "e_convergence": 1.e-10, "d_convergence": 1.e-9,
                      "use_cuest": False, "cuest_mixed_precision": False})
    return mol


def _potential_matrix(basis, charges, use_cuest):
    extern = psi4.core.ExternalPotential()
    for q, x, y, z in charges:
        extern.addCharge(q, x, y, z)
    psi4.set_options({"use_cuest": use_cuest})
    try:
        return extern.computePotentialMatrix(basis).np.copy()
    finally:
        psi4.set_options({"use_cuest": False})


@uusing("cuest")
@pytest.mark.parametrize("ncharge", [1, 4, 500])
def test_cuest_point_charge_matrix(ncharge):
    mol = _water()
    basis = psi4.core.BasisSet.build(mol, "ORBITAL", "aug-cc-pvdz")
    if ncharge > len(_POINTS):
        rng = np.random.default_rng(7)
        charges = np.column_stack([rng.normal(size=ncharge), rng.uniform(-15., 15., size=(ncharge, 3))]).tolist()
    else:
        charges = _POINTS[:ncharge]
    cpu = _potential_matrix(basis, charges, False)
    gpu = _potential_matrix(basis, charges, True)
    assert np.abs(cpu).max() > 1.e-3
    np.testing.assert_allclose(gpu, gpu.T, atol=1.e-13, rtol=0)
    np.testing.assert_allclose(gpu, cpu, atol=1.e-10 * max(1., np.abs(cpu).max()), rtol=0)


@uusing("cuest")
@pytest.mark.parametrize("spec", ["points", "points+diffuse"])
def test_cuest_external_potential_scf(spec, tmp_path):
    mol = _water()
    external = {"points": _POINTS}
    if spec == "points+diffuse":
        external["diffuse"] = _DIFFUSE
    cpu = psi4.energy("hf", molecule=mol, external_potentials=external)
    out = tmp_path / "cuest.out"
    psi4.core.set_output_file(str(out), False)
    psi4.set_options({"use_cuest": True})
    try:
        gpu = psi4.energy("hf", molecule=mol, external_potentials=external)
    finally:
        psi4.set_options({"use_cuest": False})
        psi4.core.close_outfile()
    assert abs(gpu - cpu) < 1.e-6
    assert (_WARNING in out.read_text()) == (spec == "points+diffuse")


@uusing("cuest")
def test_cuest_external_potential_dlpno_ccsdt_cp():
    """End-to-end GPU DLPNO-CCSD(T) with GPU point charges and ghost-atom CP."""
    psi4.set_num_threads(2)
    dimer = psi4.geometry("""
        0 1
        O  0.000000  0.000000  0.000000
        H  0.757000  0.586000  0.000000
        H -0.757000  0.586000  0.000000
        --
        0 1
        O  0.000000  0.000000  2.900000
        H  0.000000  0.757000  3.486000
        H  0.000000 -0.757000  3.486000
        units angstrom
        symmetry c1
        no_com
        no_reorient
    """)
    mono_a_gh = psi4.geometry("""
        0 1
        O  0.000000  0.000000  0.000000
        H  0.757000  0.586000  0.000000
        H -0.757000  0.586000  0.000000
        --
        0 1
        @O 0.000000  0.000000  2.900000
        @H 0.000000  0.757000  3.486000
        @H 0.000000 -0.757000  3.486000
        units angstrom
        symmetry c1
        no_com
        no_reorient
    """)
    charges = [
        [ 0.80,  4.5,  1.0,  0.5],
        [-0.80, -4.5, -1.0,  2.5],
        [ 0.45,  1.2,  5.0,  6.5],
        [-0.45, -1.2, -5.0, -2.5],
    ]
    for mol in (dimer, mono_a_gh):
        psi4.core.clean_options()
        psi4.core.clean_variables()
        base_opts = {
            "basis": "cc-pvdz",
            "scf_type": "df",
            "freeze_core": True,
            "e_convergence": 1.e-10,
            "d_convergence": 1.e-10,
            "ints_tolerance": 1.e-12,
            "save_jk": False,
            "cuest_mixed_precision": False,
            "pno_convergence": "TIGHT",
        }
        psi4.set_options({**base_opts, "use_cuest": False})
        cpu = psi4.energy("dlpno-ccsd(t)", molecule=mol, external_potentials=charges)
        psi4.core.clean_options()
        psi4.core.clean_variables()
        psi4.set_options({**base_opts, "use_cuest": True})
        try:
            gpu = psi4.energy("dlpno-ccsd(t)", molecule=mol, external_potentials=charges)
        finally:
            psi4.set_options({"use_cuest": False})
        assert abs(gpu - cpu) < 1.e-7

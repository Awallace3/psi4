"""CPSCF operator, symmetry, borrowed-exchange, Grid-K, and SAPT(DFT) CPKS checks."""

import numpy as np
import pytest
import psi4

from addons import uusing

pytestmark = [pytest.mark.psi, pytest.mark.api, pytest.mark.quick]


def _wavefunction(method="hf", unrestricted=False, symmetry="c1", use_cuest=False):
    psi4.core.clean()
    psi4.core.clean_options()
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
        "use_cuest": use_cuest, "cuest_xc": use_cuest, "cuest_mixed_precision": False,
        "dft_radial_points": 75, "dft_spherical_points": 302,
    })
    return psi4.energy(method, molecule=mol, return_wfn=True)[1]


def _rotations(wfn, unrestricted, count=2, blocked=False):
    rng = np.random.default_rng(451)
    ret = []
    for _ in range(count):
        for spin in (("a", "b") if unrestricted else ("a",)):
            subset = getattr(wfn, f"C{spin}_subset")
            occ, vir = subset("SO", "OCC"), subset("SO", "VIR")
            if blocked:
                arrays = [rng.normal(size=(o, v)) * 0.01 for o, v in zip(occ.coldim(), vir.coldim())]
            else:
                arrays = rng.normal(size=(sum(occ.coldim()), sum(vir.coldim()))) * 0.01
            ret.append(psi4.core.Matrix.from_array(arrays))
    return ret


def _assert_matrices(ref, got, atol=1.e-8):
    assert len(ref) == len(got)
    for a, b in zip(ref, got):
        assert list(a.rowdim()) == list(b.rowdim()) and list(a.coldim()) == list(b.coldim())
        assert a.symmetry() == b.symmetry()
        for aa, bb in zip(a.to_array(), b.to_array()) if a.nirrep() > 1 else [(a.np, b.np)]:
            np.testing.assert_allclose(bb, aa, rtol=0, atol=atol)


def _response_jk(wfn, use_cuest):
    psi4.set_options({"use_cuest": use_cuest})
    jk = psi4.core.JK.build_JK(wfn.basisset(), wfn.get_basisset("DF_BASIS_SCF"))
    func = wfn.functional()
    jk.set_do_J(True)
    jk.set_do_K(func.is_x_hybrid())
    jk.set_do_wK(func.is_x_lrc())
    jk.set_wcombine(False)
    jk.set_omega(func.x_omega())
    jk.set_omega_alpha(func.x_alpha())
    jk.set_omega_beta(func.x_beta())
    jk.initialize()
    return jk


@pytest.mark.parametrize("unrestricted", [False, True])
def test_cpscf_separate_operator_and_mixed_symmetry(unrestricted):
    """Every J/K component and mixed AO/SO batch projects and solves consistently."""
    wfn = _wavefunction(unrestricted=unrestricted, symmetry="c2v")
    dense = _rotations(wfn, unrestricted, count=1)
    blocked = _rotations(wfn, unrestricted, count=1, blocked=True)
    for apply in (wfn.onel_Hx, wfn.cphf_Hx, lambda x: wfn.twoel_Hx(x, False, "MO")):
        ref = [m.clone() for x in (dense, blocked) for m in apply(x)]
        _assert_matrices(ref, apply(dense + blocked), atol=1.e-11)
    rhs = dense + blocked
    solved = wfn.cphf_solve(rhs, 1.e-10, 100, 0)
    assert wfn.cphf_converged()
    _assert_matrices(rhs, wfn.cphf_Hx(solved), atol=1.e-10)


@uusing("cuest")
@uusing("cuda_cc8")
@pytest.mark.cuest
@pytest.mark.parametrize("unrestricted", [False, True])
def test_cuest_cpscf_borrowed_bare_k_and_symmetry(unrestricted):
    """Borrowed bare-K cuESTJK rescales for global hybrids and rejects mismatched LRC omega."""
    wfn = _wavefunction("pbe0", unrestricted, symmetry="c2v", use_cuest=True)
    dense = _rotations(wfn, unrestricted, count=1)
    blocked = _rotations(wfn, unrestricted, count=1, blocked=True)
    ref = [m.clone() for x in (dense, blocked) for m in wfn.cphf_Hx(x)]
    _assert_matrices(ref, wfn.cphf_Hx(dense + blocked), atol=1.e-11)

    # Borrow bare-K (alpha=1, beta=0) without mutating plan back
    jk = wfn.jk()
    jk.set_omega_alpha(1.0)
    jk.set_omega_beta(0.0)
    _assert_matrices(ref, wfn.cphf_Hx(dense + blocked), atol=1.e-8)
    assert jk.get_omega_alpha() == 1.0 and jk.get_omega_beta() == 0.0

    # Incompatible omega rejected on LRC hybrid
    wfn_lrc = _wavefunction("cam-b3lyp", unrestricted, use_cuest=True)
    wfn_lrc.jk().set_omega(0.1)
    with pytest.raises(RuntimeError, match="combined-exchange JK plan is incompatible"):
        wfn_lrc.cphf_Hx(_rotations(wfn_lrc, unrestricted, count=1))


@uusing("cuest")
@uusing("cuda_cc8")
@pytest.mark.cuest
@pytest.mark.parametrize("unrestricted", [False, True])
def test_cuest_gridk_directj_cpks(unrestricted):
    """Fixed CPU orbitals/XC isolate Grid-K + Direct-J in CPKS and borrowed bare-K."""
    wfn = _wavefunction("pbe0", unrestricted)
    rhs = _rotations(wfn, unrestricted, count=2)
    original = wfn.jk()
    psi4.set_options({"scf_type": "direct"})
    ref_jk = psi4.core.JK.build_JK(wfn.basisset(), wfn.get_basisset("DF_BASIS_SCF"))
    ref_jk.set_do_J(True); ref_jk.set_do_K(True); ref_jk.initialize()
    wfn.set_jk(ref_jk)
    expected = [m.np.copy() for m in wfn.cphf_Hx(rhs)]
    psi4.set_options({
        "scf_type": "df", "use_cuest": True, "cuest_j_build": "DIRECT", "cuest_k_build": "GRID",
        "dft_radial_points": 99, "dft_spherical_points": 590, "dft_pruning_scheme": "none",
        "cuest_directj_density_threshold": 0.0,
    })
    jk = _response_jk(wfn, True)
    try:
        wfn.set_jk(jk)
        for ref, got in zip(expected, wfn.cphf_Hx(rhs)):
            np.testing.assert_allclose(got.np, ref, atol=2.e-5, rtol=0)
        solved = wfn.cphf_solve(rhs, 1.e-9, 100, 0)
        assert wfn.cphf_converged()
        for ref, got in zip(rhs, wfn.cphf_Hx(solved)):
            np.testing.assert_allclose(got.np, ref.np, atol=1.e-9, rtol=0)
        jk.set_omega_alpha(1.0)
        for ref, got in zip(expected, wfn.cphf_Hx(rhs)):
            np.testing.assert_allclose(got.np, ref, atol=2.e-5, rtol=0)
        assert jk.get_omega_alpha() == 1.0
    finally:
        wfn.set_jk(original)
        jk.finalize()
        ref_jk.finalize()
        psi4.set_options({"cuest_j_build": "DF", "cuest_k_build": "DF", "use_cuest": False})


@pytest.mark.saptdft
@pytest.mark.dftd4
@uusing("cuest")
@uusing("cuda_cc8")
@uusing("dftd4")
@pytest.mark.cuest
def test_cuest_saptdft_cpks_induction_device_cg(tmp_path):
    """End-to-end SAPT(DFT)-D4(I) CPKS induction: host CG vs CUEST_DEVICE_CG."""
    dimer = """
    0 1
    O  -0.702196054  -0.056060256   0.009942262
    H  -1.022193224   0.846775782  -0.011488714
    H   0.257521062   0.042121496   0.005218999
    --
    0 1
    O   2.268880784   0.026340101   0.000508029
    H   2.645502399  -0.412039965   0.766632411
    H   2.641145101  -0.449872874  -0.744894473
    units angstrom
    """
    values = {}
    for device_cg in (False, True):
        psi4.core.clean()
        psi4.core.clean_options()
        psi4.core.set_output_file(str(tmp_path / f"sapt-{device_cg}.out"), False)
        psi4.geometry(dimer)
        psi4.set_options({
            "basis": "cc-pvdz", "scf_type": "df", "SAPT_DFT_FUNCTIONAL": "pbe0",
            "SAPT_DFT_GRAC_SHIFT_A": 0.136, "SAPT_DFT_GRAC_SHIFT_B": 0.136,
            "SAPT_DFT_INDUCTION_TYPE": "CPKS", "SAPT_DFT_DO_DHF": True,
            "ORBITAL_OPTIMIZER_PACKAGE": "INTERNAL", "USE_CUEST": True, "CUEST_XC": True,
            "CUEST_DEVICE_CG": device_cg, "CUEST_MIXED_PRECISION": False,
        })
        psi4.energy("sapt(dft)-d4(i)")
        values[device_cg] = {k: psi4.variable(k) for k in (
            "SAPT IND ENERGY", "SAPT ELST ENERGY", "SAPT EXCH ENERGY", "SAPT TOTAL ENERGY")}
        psi4.core.close_outfile()
    for key in values[False]:
        assert psi4.compare_values(values[False][key], values[True][key], 8, f"device CG SAPT: {key}")

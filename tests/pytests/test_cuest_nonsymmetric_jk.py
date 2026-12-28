import numpy as np
import psi4
import pytest

from addons import uusing

pytestmark = [pytest.mark.psi, pytest.mark.api]

# Response solvers (CPHF, TDHF) call JK with C_left != C_right.

_water = """
0 1
O   0.000000  0.000000  0.117790
H   0.000000  0.755453 -0.471161
H   0.000000 -0.755453 -0.471161
symmetry c1
no_reorient
no_com
"""

_options = {
    "basis": "aug-cc-pvdz",
    "df_basis_scf": "aug-cc-pvdz-jkfit",
    "scf_type": "df",
    "cuest_mixed_precision": False,
    "e_convergence": 10,
    "d_convergence": 10,
}


@pytest.mark.quick
@uusing("cuest")
@uusing("cuda_cc8")
@pytest.mark.parametrize(
    "omega,atol",
    [
        pytest.param(None, 1.0e-10, id="hf"),
        # cuEST and MemDFJK long-range exchange differ beyond 1e-10 for symmetric densities too
        pytest.param((0.157706, 0.842294, 0.3), 1.0e-4, id="range_separated"),
    ])
@pytest.mark.parametrize("symmetric", [
    pytest.param(True, id="symmetric"),
    pytest.param(False, id="nonsymmetric"),
])
def test_cuest_jk_nonsymmetric(symmetric, omega, atol):
    """cuESTJK matches MemDFJK when C_left != C_right."""
    psi4.core.clean()
    psi4.core.clean_options()
    psi4.set_options({**_options, "use_cuest": False})
    mol = psi4.geometry(_water)
    _, wfn = psi4.energy("hf", molecule=mol, return_wfn=True)
    aux = wfn.get_basisset("DF_BASIS_SCF")

    c_left = np.asarray(wfn.Ca_subset("AO", "OCC"))
    c_right = c_left + 0.05 * np.random.default_rng(1).normal(size=c_left.shape)

    results = {}
    for use_cuest in (False, True):
        psi4.set_options({"use_cuest": use_cuest})
        jk = psi4.core.JK.build(wfn.basisset(), aux, "MEM_DF")
        if omega is not None:
            alpha, beta, w = omega
            jk.set_do_wK(True)
            jk.set_omega(w)
            if use_cuest:
                jk.set_omega_alpha(alpha)
                jk.set_omega_beta(beta)
        jk.initialize()
        jk.C_left_add(psi4.core.Matrix.from_array(c_left))
        if not symmetric:
            jk.C_right_add(psi4.core.Matrix.from_array(c_right))
        jk.compute()
        J = np.asarray(jk.J()[0]).copy()
        K = np.asarray(jk.K()[0]).copy()
        if omega is not None and not use_cuest:
            # cuESTJK returns alpha K + beta wK in K.
            K = alpha * K + beta * np.asarray(jk.wK()[0])
        results[use_cuest] = (J, K)
        jk.finalize()

    (J_cpu, K_cpu), (J_gpu, K_gpu) = results[False], results[True]
    if not symmetric:
        assert np.abs(K_cpu - K_cpu.T).max() > 1.0e-2
    assert np.allclose(J_gpu, J_cpu, rtol=0, atol=1.0e-10)
    assert np.allclose(K_gpu, K_cpu, rtol=0, atol=atol)


def _response(calc, use_cuest):
    psi4.core.clean()
    psi4.core.clean_options()
    psi4.core.clean_variables()
    psi4.set_options({**_options, "use_cuest": use_cuest, "tdscf_states": 3, "tdscf_tda": False})
    mol = psi4.geometry(_water)
    if calc == "polarizability":
        psi4.properties("hf", properties=["dipole_polarizabilities"], molecule=mol)
        key = "DIPOLE POLARIZABILITY"
    else:
        psi4.energy("td-hf", molecule=mol)
        key = "EXCITATION ENERGY"
    return {k: v for k, v in psi4.core.variables().items() if key in k and isinstance(v, float)}


@pytest.mark.quick
@uusing("cuest")
@uusing("cuda_cc8")
@pytest.mark.parametrize("calc", ["polarizability", "tdhf"])
def test_cuest_hf_response(calc):
    """HF static polarizability and RPA excitation energies match CPU psi4."""
    ref = _response(calc, False)
    gpu = _response(calc, True)
    assert ref
    assert gpu.keys() == ref.keys()
    for k in ref:
        assert psi4.compare_values(ref[k], gpu[k], 1.0e-6, k)

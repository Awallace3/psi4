"""ADIIS must neither raise nor return a bad step when SLSQP cannot solve the ADIIS subproblem (psi4/psi4#2641).

The subproblems were captured from ADIIS calls 4-6 of the issue's second input (wB97M-V/def2-TZVPPD
benzene dimer, DFT_VV10_B = DFT_VV10_C = 0.01), where the model's coefficients reach ~3e5 Eh.
Coefficients are relative to the newest stored vector, so its vertex has model energy 0.
"""
import numpy as np
import pytest

from psi4.driver.procrouting.diis import DIIS, StoragePolicy

pytestmark = [pytest.mark.psi, pytest.mark.api]

# SLSQP fails from the all-ones start; the old retry converged from the simplex centre.
_K3_LINEAR = np.array([238758.65274938894, 141567.4680227281, 48870.934123857354, 0.0])
_K3_QUADRATIC = np.array([[-259023.65241760993, -159488.4977789491, -59265.82466144924, 0.0], [-179625.49104100477, -129256.17357644706, -53324.929138391075, 0.0], [-73163.9819283172, -59892.380719468434, -32537.406372616708, 0.0], [0.0, 0.0, 0.0, 0.0]])

# SLSQP fails from both the all-ones start and the simplex centre.
_K4_LINEAR = np.array([299345.8346850992, 203219.14875944285, 103145.32355199999, 36056.69256930123, 0.0])
_K4_QUADRATIC = np.array([[-343475.60293926776, -240408.9392297587, -129001.3535354163, -47829.38015081704, 0.0], [-265141.94036462647, -211241.1138279774, -124124.95681409066, -48893.87895266514, 0.0], [-151303.13994317385, -134500.02966280316, -95960.14273966319, -41516.58764415282, 0.0], [-59921.461156351725, -56389.95208443783, -45205.03950836032, -23298.89078539057, 0.0], [0.0, 0.0, 0.0, 0.0, 0.0]])

# SLSQP fails from the all-ones start; from the simplex centre it reports success at model energy +9.3e4 Eh,
# far above the newest stored vector's 0.
_K5_LINEAR = np.array([339672.5064528615, 247215.61397937848, 145583.78214203357, 71124.37091541104, 21964.990606921725, 0.0])
_K5_QUADRATIC = np.array([[-401407.1334025285, -299389.57020811224, -184860.0889072147, -94236.65226761613, -32164.1404137536, 0.0], [-326743.26427942957, -273891.5382593289, -183653.48563833925, -98970.94452146045, -35833.9338660425, 0.0], [-211346.45722859376, -195592.44746372732, -153930.66493417748, -90035.64658305212, -34275.92723594968, 0.0], [-112593.99819727126, -110111.58964154031, -95804.78145868343, -64447.169480321085, -26905.14699207448, 0.0], [-39569.849302129296, -40618.94981795875, -37497.05421122507, -28045.59095569639, -13802.45925288528, 0.0], [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]])

SUBPROBLEMS = [
    pytest.param(_K3_LINEAR, _K3_QUADRATIC, id="call4"),
    pytest.param(_K4_LINEAR, _K4_QUADRATIC, id="call5"),
    pytest.param(_K5_LINEAR, _K5_QUADRATIC, id="call6"),
]


def _adiis(linear, quadratic, tmp_path):
    import psi4
    psi4.core.set_output_file(str(tmp_path / "adiis.out"), False)
    diis = DIIS(len(linear), "ADIIS fallback test", storage_policy=StoragePolicy.InCore, engines={"diis", "adiis"})
    diis.stored_vectors = [None] * len(linear)

    def populate():
        diis.adiis_linear, diis.adiis_quadratic = linear, quadratic

    diis.adiis_populate = populate
    return diis


def _output(tmp_path):
    import psi4
    psi4.core.flush_outfile()
    return (tmp_path / "adiis.out").read_text()


def _check_step(diis, x):
    """x lies on the simplex and is no worse than the best stored vector (at SLSQP's tolerance)."""
    n = len(x)
    scale = max(np.abs(diis.adiis_linear).max(), np.abs(diis.adiis_quadratic).max(), 1.0)
    assert np.all(x >= -1e-8) and np.all(x <= 1 + 1e-8)
    assert x.sum() == pytest.approx(1.0, abs=1e-6)
    assert diis.adiis_energy(x) <= min(diis.adiis_energy(np.eye(n)[i]) for i in range(n)) + 5e-6 * scale


@pytest.mark.quick
@pytest.mark.parametrize("linear,quadratic", SUBPROBLEMS)
def test_adiis_ill_scaled_subproblem(linear, quadratic, tmp_path):
    diis = _adiis(linear, quadratic, tmp_path)
    _check_step(diis, diis.adiis_coefficients())
    assert "ADIIS: SLSQP failed" in _output(tmp_path)


class _FakeResult:
    def __init__(self, x, success):
        self.x, self.success, self.message = x, success, "stubbed"


@pytest.mark.quick
@pytest.mark.parametrize("rescaled_success", [False, True], ids=["rescaled-fails", "rescaled-succeeds-badly"])
def test_adiis_falls_back_to_best_vertex(rescaled_success, monkeypatch, tmp_path):
    """The first SLSQP solve fails; the rescaled one fails or reports success at the simplex centre, far above
    the best stored vector. Either way the step must be the best vertex, never the centre."""
    import scipy.optimize
    diis = _adiis(_K5_LINEAR, _K5_QUADRATIC, tmp_path)
    n = len(_K5_LINEAR)
    centre = np.full(n, 1.0 / n)
    diis.adiis_populate()
    assert diis.adiis_energy(centre) > 1e4  # the centre is a bad step for this model
    results = iter([_FakeResult(centre, False), _FakeResult(centre, rescaled_success)])
    monkeypatch.setattr(scipy.optimize, "minimize", lambda *a, **k: next(results))
    x = diis.adiis_coefficients()

    assert np.array_equal(x, np.eye(n)[n - 1])  # the newest stored vector is this model's best vertex
    _check_step(diis, x)
    assert "using the lowest-model-energy stored vector" in _output(tmp_path)


@pytest.mark.scf
def test_adiis_slsqp_fallback_scf(tmp_path):
    """Benzene with non-physical VV10 (b = C = 0.01): the old code raised at SCF iteration 2."""
    import psi4
    out = str(tmp_path / "adiis_fallback_scf.out")
    psi4.core.set_output_file(out, False)
    psi4.geometry("""
    0 1
    C  0.000  1.396 0
    C  1.209  0.698 0
    C  1.209 -0.698 0
    C  0.000 -1.396 0
    C -1.209 -0.698 0
    C -1.209  0.698 0
    H  0.000  2.479 0
    H  2.147  1.240 0
    H  2.147 -1.240 0
    H  0.000 -2.479 0
    H -2.147 -1.240 0
    H -2.147  1.240 0
    symmetry c1
    no_reorient
    no_com
    """)
    psi4.set_options({
        "basis": "def2-svpd",
        "dft_vv10_b": 0.01,
        "dft_vv10_c": 0.01,
        "dft_radial_points": 50,
        "dft_spherical_points": 110,
        "dft_vv10_radial_points": 30,
        "dft_vv10_spherical_points": 110,
        "maxiter": 6,
        "fail_on_maxiter": False,
    })
    psi4.energy("wb97m-v")  # the energy is meaningless; reaching iteration 6 is the check
    psi4.core.flush_outfile()

    assert "ADIIS: SLSQP failed" in open(out).read()

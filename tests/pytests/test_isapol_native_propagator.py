# Psi4 Developers; SPDX-License-Identifier: LGPL-3.0-only
"""The declared ALDA kernel smoothing (floor and cap) used by BOUNDED_DF."""
import numpy as np

from psi4.driver.procrouting import isapol_native_propagator as pr

#: CamCASP's KERNEL-INTEGRAL-PARAMETERS, as declared by the BOUNDED_DF presets.
FD = pr.KernelSmoothing(1.e-8, 1000., .01, 1., 'FD')


def test_fd_limit_matches_the_declared_scalar_form_in_both_branches():
    s = FD
    q = np.array([0., 1., -1., 500., 999.5, 1000., 1000.5, 1010., -1010., 1e5, -1e5, 1e8])

    def scalar(x):
        z = (abs(x)/s.f_max - 1.)/s.fd_delta
        fd = (1./(1.+np.exp(z)))**s.fd_alpha if z <= 40. else np.exp(-s.fd_alpha*z)
        return x*fd if x <= s.f_max else s.f_max*fd

    np.testing.assert_allclose(s.limit(q), [scalar(x) for x in q], rtol=1.e-14, atol=0.)
    assert np.isfinite(s.limit(q)).all()
    # The cap is a cap: nothing survives far above F-MAX, and small values are untouched.
    assert abs(s.limit(np.array([1.]))[0] - 1.) < 1.e-12
    assert abs(s.limit(np.array([1.e8]))[0]) < 1.e-30


def test_floor_raises_the_density_and_never_drops_a_row():
    s = FD
    d = np.array([-1.e-30, 0., 1.e-12, 1.e-3])
    out = s.floor(d)
    assert out.shape == d.shape and np.all(out >= s.rho_epsilon)
    assert out[-1] == d[-1]

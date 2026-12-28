"""Anisotropic C_n against CamCASP and against a direct contraction of the tensors.

The reference is the output of CamCASP 7's ``casimir`` program (seven printed
digits) for two sites with the synthetic rank-2 tensors of ``_tensors`` and
``Frequencies 0.5 2``: the largest coefficient of each class of order, parity
and component rank.
"""
import numpy as np
import pytest

from psi4 import core
from psi4.driver.procrouting.isapol_anisotropic import anisotropic_dispersion

pytestmark = [pytest.mark.psi, pytest.mark.api]

LABELS = ['00']+[f'{l}{m}{c}' if m else f'{l}0' for l in range(1, 9)
                 for m in range(l+1) for c in (('c', 's') if m else ('',))]

REFERENCE = """
6 00 00 0 27.33288 | 6 00 21s 2 -2.731266 | 6 20 00 2 2.174206 | 6 20 21s 4 -0.6704016
7 00 11s 1 5.666048 | 7 00 31c 3 4.807789 | 7 10 00 1 -6.184761 | 7 10 21s 3 0.4944147
7 20 11s 3 0.3605667 | 7 22s 20 3 -1.833648 | 7 31c 00 3 -6.651462 | 7 31c 21s 5 2.373764
8 00 00 0 544.6745 | 8 00 22s 2 25.27295 | 8 10 11s 2 -1.133363 | 8 10 31c 4 -1.031085
8 20 00 2 13.67497 | 8 31c 11s 4 -1.313175 | 8 31c 20 4 5.617352 | 8 31c 31c 6 -5.697937
9 00 11s 1 81.90015 | 9 00 31c 3 52.1208 | 9 10 00 1 -74.93075 | 9 10 22s 3 -1.765116
9 22c 11s 3 1.358485 | 9 22c 21c 3 7.04057 | 9 31c 00 3 -60.43876 | 9 43s 31c 7 6.187937
10 00 00 0 5025.929 | 10 00 22s 2 139.4794 | 10 22c 00 2 99.63924 | 10 43s 40 8 7.613771
"""


def _tensors():
    t = np.zeros((2, 2, 9, 9))
    for f, s, i in np.ndindex(2, 2, 9):
        for j in range(i, 9):
            if i:
                diagonal = (4. if i < 4 else 16.) if i == j else 0.
                t[f, s, i, j] = t[f, s, j, i] = (((3*i+5*j+2*s+i*j) % 7-3)/4+diagonal)/(1+f*(1+(i+j) % 2))
    return t


def _grid():
    x, g = np.polynomial.legendre.leggauss(2)
    return .5*(1+x)/(1-x), g*.5/(np.pi*(1-x)**2)


def test_anisotropic_coefficients_match_camcasp():
    c = anisotropic_dispersion(_tensors(), _grid()[1]).coefficients
    for row in REFERENCE.replace('\n', '|').split('|'):
        if row.strip():
            n, t, u, j, value = row.split()
            got = c[int(n)][1, 0, LABELS.index(t), LABELS.index(u), int(j)]
            assert got == pytest.approx(float(value), rel=2e-6), row


def test_isotropic_part_matches_isotropic_dispersion():
    t, (omega, weights) = _tensors(), _grid()
    sites = []
    for s in range(2):
        site = core.IsaIsotropicSite()
        site.label, site.origin, site.ranks = f'X{s}', [0., 0., float(s)], [1, 2]
        site.polarizabilities = core.Matrix.from_array(np.array(
            [[np.trace(t[f, s, 1:4, 1:4])/3, np.trace(t[f, s, 4:, 4:])/5] for f in range(2)]))
        sites.append(site)
    model = core.IsaIsotropicModel(omega.tolist(), sites, 'test')
    c = anisotropic_dispersion(t, weights).coefficients
    for pair in core.isa_isotropic_dispersion(model, model, weights.tolist(), 10).pairs:
        for item in pair.coefficients:
            assert c[item.order][pair.site_a, pair.site_b, 0, 0, 0] == pytest.approx(item.value, rel=1e-12)


def test_energy_matches_direct_dipole_contraction():
    """E6 = -sum_f w alpha_A alpha_B T T with the Cartesian dipole tensor, sites in rotated axes."""
    t, weights = _tensors(), _grid()[1]
    q = np.linalg.qr(np.array([[1., 2., 0.], [-1., 1., 3.], [2., 0., 1.]]))[0]
    q = q*np.sign(np.linalg.det(q))
    fa, fb, r = q, q @ q, np.array([3., -2., 5.])
    order = [2, 0, 1]  # local z, x, y
    d = np.linalg.norm(r)
    dipole = np.eye(3)/d**3-3*np.outer(r, r)/d**5
    dipole = fa.T[order] @ dipole @ fb.T[order].T
    direct = -np.einsum('f,fac,fbd,ab,cd', weights, t[:, 0, 1:4, 1:4], t[:, 1, 1:4, 1:4], dipole, dipole)
    result = anisotropic_dispersion(t[:, :1], weights, t[:, 1:], max_order=6)
    assert result.energies([fa], [[0., 0., 0.]], [fb], [r])[6][0, 0] == pytest.approx(direct, rel=1e-12)

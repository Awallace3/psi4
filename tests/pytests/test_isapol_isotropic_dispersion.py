"""Supplied-model isotropic identities; no anisotropic/native/localization claim."""
import numpy as np
import pytest
import psi4

c = psi4.core


def site(label="A", ranks=(1, 2, 3, 4), values=None):
    s = c.IsaIsotropicSite()
    s.label, s.origin, s.ranks = label, [0., 0., 0.], list(ranks)
    s.polarizabilities = c.Matrix.from_array(np.ones((2, len(ranks))) if values is None else np.asarray(values, dtype=float))
    return s


def model(sites=None, frequencies=(0., 1.)):
    return c.IsaIsotropicModel(list(frequencies), [site()] if sites is None else sites, "supplied test model")


def coefficients(a=None, b=None, weights=(0., 1.), order=12):
    result = c.isa_isotropic_dispersion(a or model(), b or model(), list(weights), order)
    return result.pairs[0].coefficients


@pytest.mark.parametrize("ranks,complete,values", [
    ((1,), [True, False, False, False], [6., 0., 0., 0.]),
    ((1, 2), [True, True, False, False], [6., 30., 70., 0.]),
    ((1, 2, 3), [True, True, True, False], [6., 30., 126., 420.]),
    ((1, 2, 3, 4), [True]*4, [6., 30., 126., 510.]),
])
def test_truncated_models(ranks, complete, values):
    # Independent low-rank isotropic identities, cp includes 1/(2*pi).
    m = model([site(ranks=ranks)])
    result = coefficients(m, m)
    assert [x.order for x in result] == [6, 8, 10, 12]
    assert [x.complete for x in result] == complete
    assert [x.value for x in result] == values
    for x in result:
        required = {(la, x.order//2-1-la) for la in range(1, x.order//2-1)}
        included = set(map(tuple, x.included_rank_pairs))
        missing = set(map(tuple, x.missing_rank_pairs))
        assert included | missing == required and not included & missing


def test_different_models_exchange_and_all_site_pairs():
    a = model([site("O", (1, 2), [[10., 20.], [2., 3.]]), site("H", (1,), [[5.], [4.]])])
    b = model([site("X", (1, 3), [[1., 2.], [7., 11.]])])
    ab = c.isa_isotropic_dispersion(a, b, [0., .5])
    ba = c.isa_isotropic_dispersion(b, a, [0., .5])
    assert [(p.site_a, p.site_b) for p in ab.pairs] == [(0, 0), (1, 0)]
    assert ab.labels_a == ["O", "H"] and ab.labels_b == ["X"]
    assert ab.method == "supplied_local_isotropic" and ab.units == "atomic_units"
    for p, reverse in zip(ab.pairs, ba.pairs):
        for x, y in zip(p.coefficients, reverse.coefficients):
            assert x.value == y.value
            assert set(map(tuple, x.included_rank_pairs)) == {(lb, la) for la, lb in y.included_rank_pairs}
    assert ab.pairs[0].coefficients[0].value == 6*.5*2*7
    assert ab.pairs[0].coefficients[1].value == 15*.5*3*7
    assert not ab.pairs[0].coefficients[1].complete


def test_zero_available_rank_is_not_missing():
    a = model([site(ranks=(1, 2), values=np.zeros((2, 2)))])
    result = coefficients(a, a)
    assert result[1].value == 0 and result[1].complete
    assert result[2].value == 0 and not result[2].complete
    assert result[2].included_rank_pairs == [[2, 2]]


def test_lorentz_oscillator_analytic_integral():
    # Integral_0^inf [a wa^2/(wa^2+w^2)] [b wb^2/(wb^2+w^2)] dw
    # = pi*a*b*wa*wb/(2*(wa+wb)). Use independent high-order mapped quadrature.
    nodes, weights = np.polynomial.legendre.leggauss(80)
    omega = (1+nodes)/(1-nodes)
    cp = weights/(np.pi*(1-nodes)**2)
    aa, bb, wa, wb = 2.3, 4.1, .8, 1.7
    ranks = np.arange(1, 5)
    avals = aa*wa**2/(wa**2+omega[:, None]**2)*ranks[None, :]
    bvals = bb*wb**2/(wb**2+omega[:, None]**2)*(ranks[None, :]+1)
    a = model([site(values=avals)], omega)
    b = model([site(values=bvals)], omega)
    integral = aa*bb*wa*wb/(4*(wa+wb))  # includes 1/(2*pi)
    factors = [[(1, 1, 6)], [(1, 2, 15), (2, 1, 15)],
               [(1, 3, 28), (2, 2, 70), (3, 1, 28)],
               [(1, 4, 45), (2, 3, 210), (3, 2, 210), (4, 1, 45)]]
    for x, terms in zip(coefficients(a, b, cp), factors):
        np.testing.assert_allclose(x.value, integral*sum(la*(lb+1)*f for la, lb, f in terms), rtol=1e-14)


def test_two_by_two_pairs_and_exchange_indices():
    a = model([site("A0", (1,), [[0.], [2.]]), site("A1", (1,), [[0.], [3.]])])
    b = model([site("B0", (1,), [[0.], [5.]]), site("B1", (1,), [[0.], [7.]])])
    ab = c.isa_isotropic_dispersion(a, b, [0., 1.], 6)
    ba = c.isa_isotropic_dispersion(b, a, [0., 1.], 6)
    reverse = {(p.site_a, p.site_b): p.coefficients[0].value for p in ba.pairs}
    assert len(ab.pairs) == len(reverse) == 4
    for p in ab.pairs:
        expected = 6*[2., 3.][p.site_a]*[5., 7.][p.site_b]
        assert p.coefficients[0].value == expected == reverse[p.site_b, p.site_a]


def test_scalar_trace_normalization_rank_blocks():
    # Supplied isotropic Racah block alpha_ll=alpha_l I_(2l+1) gives
    # alpha_l on trace averaging, independently of block dimension.
    scalars = [2., 3., 5., 7.]
    blocks = [np.eye(2*l+1)*scalars[l-1] for l in range(1, 5)]
    extracted = [np.trace(block)/(2*l+1) for l, block in enumerate(blocks, 1)]
    a = model([site(values=[extracted, extracted])])
    result = coefficients(a, a)
    expected = [6*2**2, 30*2*3, 56*2*5+70*3**2, 90*2*7+420*3*5]
    np.testing.assert_allclose([x.value for x in result], expected, rtol=0., atol=0.)

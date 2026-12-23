"""Independent supplied PFIT mathematics, not native molecular acceptance.

No reference-file parser, target reconstruction from the fitted tensors, or
availability skip: parent must build the new API before running this file.
"""
import math

import numpy as np
import pytest
import psi4

c = psi4.core


def matrix(a):
    a = np.asarray(a, dtype=float)
    m = c.IsaPfitMatrix()
    m.rows, m.cols = a.shape
    m.values = a.ravel().tolist()
    return m


def array(m):
    return np.array(m.values).reshape(m.rows, m.cols)


def batch(label, fields, targets):
    b = c.IsaPfitBatch()
    b.label = label
    b.points_bohr = [[float(i), 0., 0.] for i in range(len(fields))]
    b.fields = matrix(fields)
    b.targets = targets
    return b


def problem(tensors=None, batches=None, penalty=None, anchor=None, fixed=None):
    tensors = np.array([[[1.]]]) if tensors is None else np.asarray(tensors)
    n, nc, _ = tensors.shape
    p = c.IsaPfitProblem()
    m = c.IsaPfitModel()
    m.channel_labels = [f"channel{i}" for i in range(nc)]
    m.parameter_labels = [f"parameter{i}" for i in range(n)]
    m.parameter_units = ["atomic_units"] * n
    m.parameter_tensors = [matrix(t) for t in tensors]
    m.fixed = [False] * n if fixed is None else fixed
    m.fixed_values = [3.] * n
    m.provenance = "test-only explicit global Cartesian channels, full listed tensors; no localization"
    p.model = m
    p.batches = [batch("one", [[1.]], [2.])] if batches is None else batches
    prior = c.IsaPfitMatrixPenalty()
    prior.matrix = matrix(np.zeros((n, n)) if penalty is None else penalty)
    prior.anchor = [0.] * n if anchor is None else anchor
    p.penalty = prior
    provenance = c.IsaPfitTargetProvenance()
    provenance.origin = c.IsaPfitTargetOrigin.SyntheticAnalyticTest
    provenance.convention = c.IsaPfitTargetConvention.NegativeInducedPotentialPerUnitSourceChargeAtomicUnits
    provenance.source_id = "independent analytic test"
    provenance.generation_record = "synthetic canonical -dphi_induced/dq, Eh/e^2; no energy half or bare electrostatics"
    p.target_provenance = provenance
    return p


def lc(t, a, s=1.):
    l = c.IsaPfitLinearPenalty()
    l.coefficients, l.target, l.strength = t, a, s
    return l


@pytest.fixture(params=["NormalEquationsDSYSV", "StreamingQR"])
def options(request):
    o = c.IsaPfitOptions()
    o.solver = getattr(c.IsaPfitSolver, request.param)
    return o


def solve(p, o):
    r = c.isa_pfit_solve(p, o)
    assert r.status in (c.IsaPfitStatus.Solved, c.IsaPfitStatus.AllFixed)
    assert r.diagnostics.objective_available
    assert not r.diagnostics.native_verified
    return r


def test_pair_oracle(options):
    p = problem(batches=[batch("A", [[1.], [1.]], [1., 2., 3.]), batch("B", [[1.]], [10.])])
    r = solve(p, options)
    assert r.diagnostics.data_rows == 4
    assert [b.rows for b in r.diagnostics.batches] == [3, 1]
    np.testing.assert_allclose(array(r.normal_matrix), [[4.]])
    np.testing.assert_allclose(r.normal_rhs, [16.])
    np.testing.assert_allclose(r.parameters, [4.])
    assert r.diagnostics.data_sse == pytest.approx(50.)
    assert r.diagnostics.data_rms == pytest.approx(math.sqrt(12.5))
    assert r.diagnostics.data_max_residual == pytest.approx(6.)
    assert [b.sse for b in r.diagnostics.batches] == pytest.approx([14., 36.])


def test_lc_rhs_and_constants(options):
    p = problem()
    p.linear_penalties = [lc([2.], 5., 3.)]
    r = solve(p, options)
    np.testing.assert_allclose(array(r.normal_matrix), [[13.]])
    np.testing.assert_allclose(r.normal_rhs, [32.])
    np.testing.assert_allclose(r.parameters, [32/13])
    np.testing.assert_allclose(r.lc_penalty_rhs, [30.])
    np.testing.assert_allclose(array(r.lc_penalty_matrix), [[12.]])
    np.testing.assert_allclose(array(r.effective_penalty_matrix), [[12.]])
    np.testing.assert_allclose(r.effective_penalty_rhs, [30.])
    p.linear_penalties = [lc([1.], 1.), lc([1.], 3.), lc([0.], 4., 2.)]
    r = solve(p, options)
    np.testing.assert_allclose(r.parameters, [2.])
    assert r.diagnostics.lc_objective == pytest.approx(34.)
    assert r.diagnostics.total_objective == pytest.approx(34.)


def test_fixed_correlated_prior(options):
    p = problem([np.diag([1., 0.]), np.diag([0., 1.])],
                [batch("x", [[1., 0.]], [2.]), batch("y", [[0., 1.]], [5.])],
                [[2., 1.], [1., 2.]], [1., -1.], [True, False])
    r = solve(p, options)
    assert r.diagnostics.free_indices == [1]
    np.testing.assert_allclose(array(r.normal_matrix), [[3.]])
    np.testing.assert_allclose(r.normal_rhs, [1.], atol=1e-14)
    np.testing.assert_allclose(r.parameters, [3., 1/3])
    np.testing.assert_allclose(r.matrix_penalty_rhs, [1., -1.], atol=1e-14)
    assert r.parameters[0] == 3.


def test_channel_symmetry_not_pair_weight(options):
    p = problem([[[0., 1.], [1., 0.]]], [batch("xy", [[1., 0.], [0., 1.]], [0., 7., 0.])])
    r = solve(p, options)
    np.testing.assert_allclose(array(r.normal_matrix), [[1.]])
    np.testing.assert_allclose(r.parameters, [7.])
    assert r.diagnostics.data_sse == pytest.approx(0.)


@pytest.mark.parametrize("sign,success", [(-1., True), (1., False)])
def test_singular_prior(options, sign, success):
    p = problem([[[1.]], [[sign]]], [batch("one", [[1.]], [2.])], [[1., 1.], [1., 1.]])
    r = c.isa_pfit_solve(p, options)
    if success:
        assert r.status == c.IsaPfitStatus.Solved
        np.testing.assert_allclose(r.parameters, [1., -1.], atol=1e-12)
    else:
        assert r.status == c.IsaPfitStatus.RankDeficient
        assert r.diagnostics.numerical_rank == 1


def test_all_fixed(options):
    p = problem(fixed=[True], penalty=[[2.]], anchor=[1.])
    p.linear_penalties = [lc([0.], 4., 2.)]
    r = solve(p, options)
    assert r.status == c.IsaPfitStatus.AllFixed
    assert r.parameters == [3.]
    assert r.normal_matrix.rows == 0
    assert r.diagnostics.data_sse == pytest.approx(1.)
    assert r.diagnostics.matrix_objective == pytest.approx(8.)
    assert r.diagnostics.lc_objective == pytest.approx(32.)
    assert r.diagnostics.total_objective == pytest.approx(41.)


@pytest.mark.parametrize("chunk", [1, 2, 4, 7, 100])
def test_independent_dense_augmented_oracle(options, chunk):
    # Literal independent design for diag K0, diag K1, symmetric offdiag K2.
    # Physical batches: three points [(1,0),(0,1),(1,1)], then two [(2,1),(1,-1)].
    A = np.array([[1,0,0], [0,0,1], [0,1,0], [1,0,1], [0,1,1], [1,1,2],
                  [4,1,4], [2,-1,-1], [1,1,-2]], dtype=float)
    y = np.array([1,2,3,4,5,6,2,-1,3.])
    B = np.array([[1,2,0], [0,1,1], [1,0,1.]])
    P = B.T @ B
    h = np.array([1., -1., 2.])
    t = np.array([2., 1., -1.])
    aug = np.vstack([A, B, 2*t, np.zeros(3)])
    target = np.r_[y, B@h, 6., 5.]
    # Fixed p0=3. Eliminate from the independent augmented system.
    expect = np.r_[3., np.linalg.lstsq(aug[:, 1:], target-aug[:, 0]*3., rcond=None)[0]]
    p = problem([np.diag([1., 0.]), np.diag([0., 1.]), [[0., 1.], [1., 0.]]],
                [batch("a", [[1,0], [0,1], [1,1]], y[:6].tolist()),
                 batch("b", [[2,1], [1,-1]], y[6:].tolist())], P, h.tolist(), [True,False,False])
    p.linear_penalties = [lc(t.tolist(), 3., 4.), lc([0.,0.,0.], 5.)]
    options.qr_chunk_rows = chunk
    options.retain_pair_predictions = True
    r = solve(p, options)
    np.testing.assert_allclose(r.parameters, expect, atol=2e-13)
    np.testing.assert_allclose(array(r.normal_matrix), aug[:, 1:].T@aug[:, 1:], atol=2e-13)
    np.testing.assert_allclose(r.normal_rhs, aug[:, 1:].T@(target-aug[:, 0]*3), atol=2e-13)
    effective_p = array(r.matrix_penalty_matrix)
    np.testing.assert_array_equal(effective_p, effective_p.T)
    np.testing.assert_allclose(effective_p, P, atol=2e-13)
    assert r.diagnostics.penalty_correction_max == np.max(np.abs(effective_p-P))
    np.testing.assert_allclose(r.matrix_penalty_rhs, P@h, atol=2e-13)
    np.testing.assert_allclose(array(r.lc_penalty_matrix), 4*np.outer(t, t), atol=2e-13)
    np.testing.assert_allclose(r.lc_penalty_rhs, 12*t, atol=2e-13)
    np.testing.assert_allclose(array(r.effective_penalty_matrix), P+4*np.outer(t, t), atol=2e-13)
    np.testing.assert_allclose(r.effective_penalty_rhs, P@h+12*t, atol=2e-13)
    np.testing.assert_allclose(np.concatenate(r.predictions), A@expect, atol=2e-13)
    d = r.diagnostics
    assert d.data_sse == pytest.approx(np.linalg.norm(A@expect-y)**2)
    assert d.matrix_objective == pytest.approx(np.linalg.norm(B@(expect-h))**2)
    assert d.lc_objective == pytest.approx(4*(t@expect-3)**2+25)
    assert d.total_objective == pytest.approx(np.linalg.norm(aug@expect-target)**2)
    assert d.backward_residual < 1e-13
    if options.solver == c.IsaPfitSolver.StreamingQR:
        assert d.qr_discarded_rhs_sse == pytest.approx(d.total_objective)
        assert "singular values" in d.rank_method
        assert d.qr_r_rcond > 0
    else:
        assert "normal H" in d.rank_method
        assert d.normal_h_rcond > 0
        assert d.normal_h_norm1 == pytest.approx(np.linalg.norm(array(r.normal_matrix), 1))
        assert d.condition_estimate_available


def test_synthetic_actual_gaussian_targets_not_truncated_model(options):
    # Analytic diffuse Cartesian p_z Gaussian chi=z exp(-alpha*r^2).
    # Its Coulomb potential on +z: W(R)=pi^(3/2)/(2 alpha^(5/2) R^2)
    # * [erf(sqrt(alpha)R)-2 sqrt(alpha)R exp(-alpha R^2)/sqrt(pi)].
    # Synthetic coefficient response C=-gamma gives canonical v=gamma W_i W_j.
    # Truncated point dipole model instead uses f=1/R^2: finite-size penetration
    # makes targets genuinely outside that model, with no native acceptance claim.
    alpha, gamma = .7, .4
    radii = np.array([.5, 1., 2., 4.])
    w = np.array([math.pi**1.5/(2*alpha**2.5*r*r) *
                  (math.erf(math.sqrt(alpha)*r)-2*math.sqrt(alpha)*r*math.exp(-alpha*r*r)/math.sqrt(math.pi))
                  for r in radii])
    targets = [gamma*w[i]*w[j] for i in range(4) for j in range(i+1)]
    b = batch("gaussian", (1/radii**2)[:,None], targets)
    b.points_bohr = [[0.,0.,r] for r in radii]
    p = problem(batches=[b])
    pr = p.target_provenance
    pr.source_id = "synthetic analytic diffuse p Gaussian actual point samples"
    pr.generation_record = "analytic p Gaussian Coulomb W, C=-0.4; v=-W C W.T independent of point-dipole K"
    p.target_provenance = pr
    r = solve(p, options)
    A = np.array([1/(radii[i]**2*radii[j]**2) for i in range(4) for j in range(i+1)])
    expect = A@targets/(A@A)
    assert r.parameters == pytest.approx([expect])
    assert r.diagnostics.data_sse == pytest.approx(np.linalg.norm(A*expect-targets)**2)
    assert r.diagnostics.data_sse > .01
    assert r.target_provenance.origin == c.IsaPfitTargetOrigin.SyntheticAnalyticTest
    assert not r.diagnostics.native_verified


def test_small_positive_prior_mode_is_not_truncated(options):
    p = problem([np.diag([1., 0.]), np.diag([0., 1.])],
                [batch("x", [[1., 0.]], [2.]), batch("y", [[0., 1.]], [5.])],
                [[1., 0.], [0., 1e-24]], [0., 1e12])
    r = solve(p, options)
    assert array(r.matrix_penalty_matrix)[1, 1] == pytest.approx(1e-24, rel=1e-14, abs=0.)
    assert r.diagnostics.penalty_min_eigenvalue == pytest.approx(1e-24, rel=1e-14, abs=0.)
    assert r.diagnostics.matrix_objective > .99


def test_lc_objective_uses_scaled_rows(options):
    p = problem(tensors=[[[0.]]], fixed=[True])
    m = p.model
    # Unscaled t*p overflows, but sqrt(s)*t*p and its square are finite.
    m.fixed_values = [1e109]
    p.model = m
    p.linear_penalties = [lc([1e200], 0., 1e-320)]
    r = solve(p, options)
    residual = (np.sqrt(1e-320) * 1e200) * 1e109
    np.testing.assert_allclose(r.diagnostics.lc_objective, residual**2, rtol=1e-14, atol=0)

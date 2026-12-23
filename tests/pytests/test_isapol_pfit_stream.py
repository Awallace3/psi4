# Copyright (c) 2007-2026 The Psi4 Developers.
# SPDX-License-Identifier: LGPL-3.0-only
"""Complete-cloud design rows; small independent COPY-aware algebra."""
import numpy as np
import pytest


def row_fixture():
    from psi4 import core

    def matrix(values):
        values = np.asarray(values, dtype=float)
        result = core.IsaPfitMatrix()
        result.rows, result.cols = values.shape
        result.values = values.ravel().tolist()
        return result

    problem = core.IsaPfitRowProblem()
    model = core.IsaPfitRowModel()
    model.channel_labels = ["supplied-channel"]
    model.parameter_labels = ["a", "b"]
    model.parameter_units = ["atomic_units", "atomic_units"]
    model.fixed, model.fixed_values = [False, False], [0., 0.]
    model.provenance = "independent synthetic design; no native certification"
    problem.model = model
    cloud = core.IsaPfitCloudRows()
    cloud.label, cloud.points, cloud.full_row_count = "complete-cloud", 3, 6
    cloud.maximum_block_rows = 2
    problem.cloud = cloud
    prior = core.IsaPfitMatrixPenalty()
    prior.matrix, prior.anchor = matrix([[2., .5], [.5, 1.]]), [.1, -.2]
    problem.penalty = prior
    provenance = core.IsaPfitTargetProvenance()
    provenance.origin = core.IsaPfitTargetOrigin.SyntheticAnalyticTest
    provenance.convention = core.IsaPfitTargetConvention.NegativeInducedPotentialPerUnitSourceChargeAtomicUnits
    provenance.source_id = "small supplied complete cloud"
    provenance.generation_record = "independent canonical targets, no energy half or bare electrostatics"
    problem.target_provenance = provenance
    design = np.array([[1., 0.], [2., 1.], [0., 2.], [3., -1.], [-1., 1.], [1., 2.]])
    targets = np.array([1., .5, -2., 4., .1, -1.])
    return problem, design, targets


@pytest.mark.parametrize("solver", ["NormalEquationsDSYSV", "StreamingQR"])
def test_global_row_solver_matches_independent_penalized_equation(solver):
    from psi4 import core
    problem, design, targets = row_fixture()
    passes = []

    def blocks():
        passes.append(len(passes))
        for start in range(0, 6, 2):
            yield start, design[start:start+2].copy(), targets[start:start+2].copy()

    options = core.IsaPfitOptions()
    options.solver = getattr(core.IsaPfitSolver, solver)
    result = core.isa_pfit_solve_rows(problem, blocks, options)
    penalty = np.array([[2., .5], [.5, 1.]])
    expected = np.linalg.solve(design.T @ design+penalty,
                               design.T @ targets+penalty @ np.array([.1, -.2]))
    np.testing.assert_allclose(result.parameters, expected, atol=1e-12, rtol=1e-12)
    assert passes == [0, 1]
    assert result.diagnostics.data_rows == 6
    assert len(result.diagnostics.batches) == 1
    np.testing.assert_allclose(result.diagnostics.data_sse,
                               np.sum((design @ expected-targets)**2), rtol=1e-12)


def test_global_row_solver_is_independent_of_block_partition():
    from psi4 import core
    problem, design, targets = row_fixture()
    passes = []

    def blocks():
        step = 1 if passes else 2
        passes.append(1)
        for start in range(0, 6, step):
            yield start, design[start:start+step].copy(), targets[start:start+step].copy()

    assert core.isa_pfit_solve_rows(problem, blocks).diagnostics.data_rows == 6


@pytest.mark.parametrize("block_rows", [1, 4, 8])
def test_complete_cloud_design_keeps_cross_block_pairs_and_copy_columns(block_rows):
    from psi4.driver.procrouting import isapol_refine as R
    from psi4.driver.procrouting.isapol_pfit_stream import PackedDesignRows
    frame = tuple(map(tuple, np.eye(3)))
    sites = (R.RefinementSite("H1", "H", (0., 0., 0.), frame, 1),
             R.RefinementSite("H2", "H", (1., 0., 0.), frame, 1))
    anchor = np.zeros((4, 4))
    anchor[1, 1], anchor[2, 2] = 1., 2.
    anchor[1, 2] = anchor[2, 1] = .3
    model = R.refinement_model(sites, [anchor, anchor.copy()], cutoff=1.e-4,
                               weight_type=4, weight_coefficient=1.e-5,
                               provenance="small explicit COPY row test")
    assert model.parameter_count == 3
    fields = (np.arange(40., dtype=float).reshape(5, 8)-11)/8
    expected = []
    for i in range(5):
        for j in range(i+1):
            expected.append([
                fields[i, 1]*fields[j, 1]+fields[i, 5]*fields[j, 5],
                fields[i, 1]*fields[j, 2]+fields[i, 2]*fields[j, 1]+
                fields[i, 5]*fields[j, 6]+fields[i, 6]*fields[j, 5],
                fields[i, 2]*fields[j, 2]+fields[i, 6]*fields[j, 6]])
    source = PackedDesignRows(model, fields, block_rows=block_rows)
    assert source.row_count == 15
    fields[:] = 0.  # Replay must own its source fields.
    for _ in range(2):
        blocks = list(source.blocks())
        assert [start for start, _ in blocks] == list(range(0, 15, block_rows))
        assert all(len(values) <= block_rows for _, values in blocks)
        np.testing.assert_allclose(np.concatenate([values for _, values in blocks]), expected)
    # Two independent clouds of sizes 2 and 3 would supply only 3+6 rows.
    assert source.row_count > 2*3//2+3*4//2


@pytest.mark.parametrize("solver", ["NormalEquationsDSYSV", "StreamingQR"])
def test_shared_design_problems_match_their_lone_fits(solver):
    from psi4 import core
    problem, design, targets = row_fixture()
    second, _, _ = row_fixture()
    second.frequency_au = .4
    prior = second.penalty
    prior.anchor = [.3, .05]
    second.penalty = prior
    stacked = np.column_stack((targets, 2*targets[::-1]+.3))
    options = core.IsaPfitOptions()
    options.solver = getattr(core.IsaPfitSolver, solver)
    options.retain_pair_predictions = True
    passes = []

    def blocks():
        passes.append(1)
        for start in range(0, 6, 2):
            yield start, design[start:start+2].copy(), stacked[start:start+2].copy()

    results = core.isa_pfit_solve_rows_multi([problem, second], blocks, options)
    assert len(passes) == 2 and [r.frequency_au for r in results] == [0., .4]
    for t, (p, result) in enumerate(zip([problem, second], results)):
        def lone():
            for start in range(0, 6, 2):
                yield start, design[start:start+2].copy(), stacked[start:start+2, t].copy()
        alone = core.isa_pfit_solve_rows(p, lone, options)
        np.testing.assert_allclose(result.parameters, alone.parameters, rtol=1e-14, atol=1e-15)
        np.testing.assert_allclose(result.predictions, alone.predictions, rtol=1e-14, atol=1e-15)
        assert result.diagnostics.data_sse == pytest.approx(alone.diagnostics.data_sse, rel=1e-13)
        assert result.diagnostics.total_objective == pytest.approx(alone.diagnostics.total_objective, rel=1e-13)
    assert not np.allclose(results[0].parameters, results[1].parameters)
    model = second.model
    model.parameter_labels = ["a", "c"]
    second.model = model


def _constrained_pair(calls=None):
    """Two RHS sharing one design, with one fixed parameter and one LC row."""
    from psi4 import core
    problem, design, targets = row_fixture()
    model = problem.model
    model.fixed, model.fixed_values = [True, False], [.25, 0.]
    problem.model = model
    constraint = core.IsaPfitLinearPenalty()
    constraint.coefficients, constraint.target, constraint.strength = [1., 2.], .5, 3.
    problem.linear_penalties = [constraint]
    second, _, _ = row_fixture()
    second.model, second.linear_penalties = model, [constraint]
    prior = second.penalty
    prior.anchor = [-.4, .7]
    second.penalty = prior
    stacked = np.column_stack((targets, targets[::-1]-1.))

    def blocks():
        if calls is not None:
            calls.append(1)
        for start in range(0, 6, 2):
            yield start, design[start:start+2].copy(), stacked[start:start+2].copy()

    return problem, second, design, stacked, blocks


@pytest.mark.parametrize("solver", ["NormalEquationsDSYSV", "StreamingQR"])
def test_rows_multi_fixed_parameter_and_linear_constraint(solver):
    """Fixed values and LC rows on the streamed path, against one augmented lstsq per RHS."""
    from psi4 import core
    problem, second, design, stacked, blocks = _constrained_pair()
    options = core.IsaPfitOptions()
    options.solver = getattr(core.IsaPfitSolver, solver)
    results = core.isa_pfit_solve_rows_multi([problem, second], blocks, options)
    root = np.linalg.cholesky(np.array([[2., .5], [.5, 1.]])).T
    lc = np.sqrt(3.)*np.array([1., 2.])
    for t, (anchor, result) in enumerate(zip(([.1, -.2], [-.4, .7]), results)):
        rows = np.vstack([design, root, lc])
        rhs = np.r_[stacked[:, t], root @ np.array(anchor), np.sqrt(3.)*.5]
        free = np.linalg.lstsq(rows[:, 1:], rhs-rows[:, 0]*.25, rcond=None)[0]
        assert result.status == core.IsaPfitStatus.Solved
        np.testing.assert_allclose(result.parameters, [.25, free[0]], rtol=1e-12, atol=1e-13)
        assert result.parameters[0] == .25


def _water_like_models(frequencies=(0., .6)):
    """O to rank 2 and two COPY-equivalent hydrogens to rank 1, one model per node."""
    from psi4.driver.procrouting import isapol_refine as R
    identity = tuple(map(tuple, np.eye(3)))
    mirror = ((-1., 0., 0.), (0., -1., 0.), (0., 0., 1.))
    sites = (R.RefinementSite("O", "O", (0., 0., 0.), identity, 2),
             R.RefinementSite("H1", "H", (-1.45365196, 0., -1.12168732), mirror, 1),
             R.RefinementSite("H2", "H", (1.45365196, 0., -1.12168732), identity, 1))
    rng = np.random.default_rng(5)
    base_o = rng.normal(size=(9, 9))
    base_h = rng.normal(size=(4, 4))
    models, sources = [], []
    for omega in frequencies:
        scale = 1./(1.+omega*omega)
        anchor_o = scale*(base_o @ base_o.T/9+np.eye(9))
        anchor_h = scale*(base_h @ base_h.T/4+.5*np.eye(4))
        models.append(R.refinement_model(sites, [anchor_o, anchor_h, anchor_h.copy()],
                                         frequency_au=omega, weight_type=3, weight_coefficient=1e-3,
                                         provenance="streamed-vs-dense synthetic"))
        sources.append([anchor_o*1.1, anchor_h*.9, anchor_h*.9])
    return models, sources


def _points(count):
    rng = np.random.default_rng(17)
    v = rng.normal(size=(count, 3))
    return v/np.linalg.norm(v, axis=1)[:, None]*rng.uniform(4., 7., size=(count, 1))


@pytest.mark.parametrize("block_rows", [1, 7, 4096])
def test_streamed_refine_matches_dense_refine_and_an_independent_oracle(block_rows):
    from psi4 import core
    from psi4.driver.procrouting import isapol_refine as R
    from psi4.driver.procrouting.isapol_pfit_stream import refine_streamed
    models, sources = _water_like_models()
    points = _points(23)
    fields = R.channel_fields(points, models[0])
    packed = np.column_stack([R.pack_lower_triangle(R.point_to_point_response(fields, m, s))
                              for m, s in zip(models, sources)])
    declared = dict(target_origin=core.IsaPfitTargetOrigin.SyntheticAnalyticTest,
                    source_id="forward map of a perturbed local model",
                    generation_record="synthetic -dphi/dq, Eh/e^2")
    streamed = refine_streamed(models, points, packed, block_rows=block_rows, **declared)
    # Independent design: each variable's pair row, built from fields and the COPY entries.
    i, j = np.tril_indices(len(points))
    design = np.zeros((len(i), models[0].parameter_count))
    for k, entries in enumerate(models[0].parameter_entries):
        for site, a, b in entries:
            a, b = models[0].channel_offsets[site]+a, models[0].channel_offsets[site]+b
            design[:, k] += fields[i, a]*fields[j, b]+(fields[i, b]*fields[j, a] if a != b else 0.)
    for t, (model, fit) in enumerate(zip(models, streamed)):
        dense = R.refine(model, points, packed[:, t], fields=fields, **declared)
        np.testing.assert_allclose(fit.parameters, dense.parameters, rtol=1e-11, atol=1e-12)
        strengths, anchors = np.diag(model.strengths), np.array(model.anchors)
        oracle = np.linalg.solve(design.T @ design+strengths,
                                 design.T @ packed[:, t]+strengths @ anchors)
        np.testing.assert_allclose(fit.parameters, oracle, rtol=1e-10, atol=1e-11)
        assert fit.status == core.IsaPfitStatus.Solved and fit.model is model
        assert fit.result.frequency_au == model.frequency_au
        assert np.array_equal(fit.refined_tensors[1], fit.refined_tensors[2])
        assert not fit.refined_tensors[0].flags.writeable
        assert fit.result.parameter_units == dense.result.parameter_units
    assert not np.allclose(streamed[0].parameters, streamed[1].parameters)


def _s_auxiliary():
    from psi4 import core
    shells = []
    for centre, exponent in ((0, .7), (1, 1.3), (1, .4)):
        shell = core.IsaGaussianShell()
        shell.centre, shell.l = centre, 0
        shell.exponents, shell.coefficients = [exponent], [1.]
        shells.append(shell)
    return core.IsaExplicitBasis(core.IsaBasisRole.MolecularAux, core.IsaBasisRepresentation.Cartesian,
                                 [[0., 0., 0.], [1.2, -.3, .5]], shells)


def test_fitted_point_targets_are_minus_ptcp_with_analytic_potentials():
    """Unnormalized s shells: P(k, i) = (pi/a)^1.5 erf(sqrt(a) r)/r, independent of Libint."""
    from math import erf, pi, sqrt
    from psi4.driver.procrouting.isapol_pfit_stream import fitted_point_targets
    points = _points(40)
    centres, exponents = np.array([[0., 0., 0.], [1.2, -.3, .5], [1.2, -.3, .5]]), [.7, 1.3, .4]
    analytic = np.array([[(pi/a)**1.5*erf(sqrt(a)*np.linalg.norm(p-c))/np.linalg.norm(p-c)
                          for p in points] for c, a in zip(centres, exponents)])
    rng = np.random.default_rng(3)
    responses = [rng.normal(size=(3, 3)) for _ in range(2)]
    packed = fitted_point_targets(_s_auxiliary(), points, responses)
    i, j = np.tril_indices(len(points))
    for t, response in enumerate(responses):
        dense = -analytic.T @ response @ analytic
        # Row-major packing i*(i+1)//2+j, j <= i, of the lower triangle as given.
        np.testing.assert_allclose(packed[:, t], dense[i, j], rtol=1e-12, atol=1e-14)
    assert packed.shape == (40*41//2, 2) and packed.flags.c_contiguous

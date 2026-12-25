# Copyright (c) 2007-2026 The Psi4 Developers.
# SPDX-License-Identifier: LGPL-3.0-only
"""Bounded property chain: response -> LW -> PFIT -> isotropic C_n on live toy wavefunctions.

The stages themselves are tested with their own modules; these tests check the
orchestration: stage order and resources, ownership, cleanup, the streamed
refinement against an independent dense fit, distribution and response
selection, and refusals. Toy admissions are not molecular acceptance.
"""
import math

import numpy as np
import pytest
from psi4 import core
from psi4.driver.procrouting import isapol_bounded as driver
from psi4.driver.procrouting import isapol_bounded_response as backend
from psi4.driver.procrouting import isapol_refine as refine
from psi4.driver.procrouting.isapol_logging import StageLog

GEOMETRIES = {'water': 'O 0 0 0\nH .757 0 .586\nH -.757 0 .586',
              'ammonia': 'N 0 0 .116\nH 0 .939 -.271\nH .813197854 -.4695 -.271\nH -.813197854 -.4695 -.271'}
NAMESPACE = ('ATOMIC REFINED DISPERSION', 'REFINED DISPERSION COEFFICIENT')


def _resources(max_bytes=512*1024**2, max_work=6_000_000_000_000, max_io_bytes=64*1024**3):
    return backend.BoundedResources(max_bytes, max_work, max_io_bytes)


@pytest.fixture(scope='module', params=('water', 'ammonia'))
def small_water(request):
    """PBE0/sto-3g, Cartesian aug-cc-pVTZ-RI AUX, rank-1 refinement on 32 lattice points, 3 nodes."""
    import psi4
    from psi4.driver.procrouting.isapol_basis import BasisRecipe, ShellRecipe
    from psi4.driver.procrouting.isapol_native import Quadrature
    from psi4.driver.procrouting.isapol_native_propagator import KernelSmoothing
    core.be_quiet()
    core.clean_options()
    molecule = psi4.geometry('0 1\n'+GEOMETRIES[request.param]+'\nsymmetry c1\nno_com\nno_reorient')
    psi4.set_options({'basis': 'sto-3g', 'reference': 'rks', 'scf_type': 'pk',
                      'e_convergence': 1e-10, 'd_convergence': 1e-10,
                      'dft_radial_points': 50, 'dft_spherical_points': 110})
    _, wfn = psi4.energy('pbe0', molecule=molecule, return_wfn=True)
    origins = molecule.geometry().np
    basis = core.BasisSet.build(molecule, 'DF_BASIS_SCF', 'aug-cc-pVTZ-RI', puream=0)
    shells = []
    for i in range(basis.nshell()):
        s = basis.shell(i)
        shells.append(ShellRecipe(int(basis.shell_to_center(i)), int(s.am),
            tuple(s.exp(k) for k in range(s.nprimitive)), tuple(s.coef(k) for k in range(s.nprimitive))))
    recipe = BasisRecipe('aug-cc-pVTZ-RI', 'Psi4 shipped basis', 'Cartesian', tuple(map(tuple, origins)),
                         tuple(shells))
    sites = [refine.RefinementSite(label, label, origin, np.eye(3), 1)
             for label, origin in zip(('A', 'H1', 'H2', 'H3'), origins)]
    options = core.IsaGridOptions()
    options.radial_points, options.spherical_points = 20, 50
    grid = core.IsaGrid(molecule.clone(), options)
    lattice = core.FitPointsOptions()
    lattice.npoints, lattice.seed, lattice.lolim, lattice.hilim = 32, 1, 2., 4.
    args = dict(caller_converged=True, distribution='df_centre_analytic', sites=sites,
        bonds=[(0, i) for i in range(1, len(sites))], quadrature=Quadrature.from_casimir(core.CasimirGrid(2, .5)),
        response_grid=np.column_stack((grid.x(), grid.y(), grid.z(), grid.w())),
        smoothing=KernelSmoothing(1e-8, 1000., .01, 1., 'FD'), shell_cutoff=1e-7,
        charge_penalty=1000., anchor_metric_damping=.0005, lattice_options=lattice,
        localization_rank_limit=2, weight_type=4, weight_coefficient=1e-5, cutoff=1e-4,
        resources=_resources(), scf_correction='NONE', max_order=6)
    return wfn, recipe, args


def _owned_names(wfn):
    from psi4.driver.procrouting.isapol_logging import _report_owned
    return {k for k in list(wfn.scalar_variables())+list(wfn.array_variables()) if _report_owned(k, *NAMESPACE)}


def _c6(result):
    return [c.value for pair in result.dispersion.pairs for c in pair.coefficients]


def _stage_names(result):
    return [s['stage'] for s in result.resources['stages']]


def test_live_chain_completes_in_order_and_cleans_checkpoints(small_water, tmp_path):
    messages = []
    wfn, recipe, args = small_water
    result = driver.bounded_properties(wfn, recipe, **args, scratch_directory=tmp_path,
                                       log=StageLog(3, writer=messages.append))
    text = ''.join(messages)
    for name in ('Native plain-DF factors', 'anchor constrained OV fit', 'target constrained OV fit',
                 'Full-grid ALDA kernel', 'H1/H2 assembly', 'Response stability checks',
                 'Native point cloud', 'Complete-cloud PFIT',
                 'isotropic dispersion from refined tensors (Casimir-Polder)', 'Bounded resource totals'):
        assert f'Stage complete: {name}' in text
    for node in range(1, 4):
        for name in ('Original H2H1 response', 'Production LW localization', 'Point-response targets'):
            assert f'Stage complete: {name}: node {node}/3' in text
    # The fixed variable set is admitted once, between node 1's LW and its targets.
    assert text.count('Stage complete: Refinement model admission') == 1
    assert (text.index('Stage complete: Production LW localization: node 1/3')
            < text.index('Stage complete: Refinement model admission')
            < text.index('Stage: Point-response targets: node 1/3'))
    assert 'Stage FAILED' not in text and 'Pairwise isotropic dispersion coefficients' in text
    # Admission order: response, cloud, then per node solve -> LW -> targets, then PFIT.
    names = _stage_names(result)
    sweep = names[names.index('retained point-response targets')+1:names.index('complete-cloud refinement')]
    assert names.index('operator stability') < names.index('native fit cloud') < names.index(
        'retained point-response targets')
    assert sweep == ['retained static reference tensors', 'H2H1 response operator']+[
        'frequency response', 'production localization', 'point-response targets']*3
    stages = {stage['stage']: stage for stage in result.resources['stages']}
    reference = stages['retained static reference tensors']
    before_reference = stages['retained point-response targets']
    assert reference['numeric_bytes']-before_reference['numeric_bytes'] == (
        8*sum(site.component_count**2 for site in args['sites']))
    assert reference['work'] == 0
    assert names[-1] == 'complete-cloud refinement'
    assert result.resources['maximum_numeric_plan'] == max(s['numeric_bytes'] for s in result.resources['stages'])
    assert result.resources['charged_work'] == sum(s['work'] for s in result.resources['stages'])
    assert len(result.refinements) == len(args['quadrature'].frequencies)
    assert all(r.status == core.IsaPfitStatus.Solved for r in result.refinements)
    assert result.resources['fit_rows'] == 3*32*33
    assert max(d['response_residual'] for d in result.diagnostics) < 1e-10
    assert all(d['response_diagnostics'] == () for d in result.diagnostics)
    assert result.provenance['distribution'] == 'df_centre_analytic'
    assert result.provenance['response'] == 'reference_h2h1'
    assert result.provenance['lw_residual_policy'] == 'reported_input_sum_rule'
    assert result.provenance['partition']['model'] == 'df_centre_analytic'
    assert all(np.isfinite(c.value) for pair in result.dispersion.pairs for c in pair.coefficients)
    assert not list(tmp_path.iterdir())
    assert not _owned_names(wfn)  # bounded_properties alone publishes nothing
    silent_messages = []
    silent = driver.bounded_properties(wfn, recipe, **args, scratch_directory=tmp_path,
                                       log=StageLog(0, writer=silent_messages.append))
    assert not silent_messages
    for reported, quiet in zip(result.refined_tensors, silent.refined_tensors):
        for a, b in zip(reported, quiet):
            np.testing.assert_array_equal(a, b)
    assert _c6(result) == _c6(silent) and silent.resources == result.resources


@pytest.mark.parametrize('small_water', ['water'], indirect=True)
def test_streamed_refinement_and_c6_match_independent_dense_oracles(small_water, tmp_path, monkeypatch):
    """Every node's streamed fit equals a dense QR fit of independently formed targets."""
    wfn, recipe, args = small_water
    captured = []
    original = driver.fitted_point_targets

    def capture(auxiliary, points, responses, **kwargs):
        captured.append((auxiliary, np.array(points), responses[0].copy()))
        return original(auxiliary, points, responses, **kwargs)

    monkeypatch.setattr(driver, 'fitted_point_targets', capture)
    result = driver.bounded_properties(wfn, recipe, **args, scratch_directory=tmp_path, log=StageLog(0))
    options = core.IsaPfitOptions()
    options.solver = core.IsaPfitSolver.StreamingQR
    source = result.provenance
    for (auxiliary, points, coefficient), fit in zip(captured, result.refinements):
        coulomb = core.IsaAuxCoulomb(auxiliary)
        potentials = np.column_stack([np.asarray(coulomb.point_potentials(core.Matrix.from_array(points[i:i+1])))
                                      for i in range(len(points))])
        targets = -np.einsum('ki,kl,lj->ij', potentials, coefficient, potentials)
        dense = refine.refine(fit.model, points, targets[np.tril_indices(len(points))], options=options,
            target_origin=core.IsaPfitTargetOrigin.NativeFittedPointResponse,
            source_id=source['state_sha256'], auxiliary_basis_id=source['auxiliary_sha256'],
            response_representation='fitted_density_coefficients', generation_record=source['model'])
        np.testing.assert_allclose(fit.parameters, dense.parameters, rtol=1e-9,
                                   atol=1e-10*np.abs(dense.parameters).max())
        assert fit.result.frequency_au == fit.model.frequency_au
    assert len(captured) == 3
    assert not np.allclose(result.refinements[0].parameters, result.refinements[2].parameters)
    # Rank-1 C6 = binomial(4, 2) sum_f w_f alpha_a(f) alpha_b(f), alpha = trace(alpha_11)/3.
    weights = result.dispersion.cp_weights
    for pair in result.dispersion.pairs:
        alpha = [[np.trace(np.asarray(r.refined_tensors[s])[1:4, 1:4])/3 for r in result.refinements]
                 for s in (pair.site_a, pair.site_b)]
        value = 0.
        for w, a, b in zip(weights, *alpha):
            if w != 0.:
                value += w*a*b
        assert pair.coefficients[0].value == pytest.approx(math.comb(4, 2)*value, rel=1e-13, abs=0.)
        assert pair.coefficients[0].unrestricted_complete


@pytest.mark.parametrize('small_water', ['water'], indirect=True)
def test_explicit_native_fdds_toy_chain(small_water, tmp_path):
    """The explicit FDDS choice reaches LW (reported-input policy), PFIT and C_n on the admitted toy."""
    wfn, recipe, args = small_water
    fdds = backend.NativeFDDSOptions(1, 1 << 30)
    reference = driver.bounded_properties(wfn, recipe, **args, scratch_directory=tmp_path, log=StageLog(0))
    messages = []
    result = driver.bounded_properties(wfn, recipe, **args, scratch_directory=tmp_path, response='native_fdds',
                                       fdds=fdds, log=StageLog(1, writer=messages.append))
    text = ''.join(messages)
    assert 'Stage complete: Reported-input LW localization: node 3/3' in text
    assert result.provenance['response'] == 'native_fdds'
    assert result.provenance['lw_residual_policy'] == 'reported_input_sum_rule'
    assert 'rank-0 remainder' in result.provenance['lw_disclosure']
    guard = result.provenance['response_provenance']['metric_guard']
    assert guard['metric_lu_rcond'] >= backend.FDDS_METRIC_RCOND_CUTOFF
    for d in result.diagnostics:
        ratios = dict(d['response_diagnostics'])
        assert ratios['native_dyson_ratio'] > 2e-13 and ratios['s2_dyson_ratio'] > 2e-13
    assert all(r.status == core.IsaPfitStatus.Solved for r in result.refinements)
    assert result.resources['frequency_rhs'] is None
    assert 'complete-cloud refinement' in _stage_names(result)
    assert 'reported-input localization' in _stage_names(result)
    assert all(np.isfinite(_c6(result))) and not np.allclose(_c6(result), _c6(reference))
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize('small_water', ['water'], indirect=True)
def test_later_nodes_penalize_exactly_the_static_node_selection(small_water, tmp_path, monkeypatch):
    """CamCASP selects the penalized variables on the static (first) node and
    writes a Penalties line for each at every later node, with that node's
    anchor and the unchanged weight formula (process_data.F90:2112-2134,
    2269-2275). Both bounded entries -- cutoff-derived and declared -- must
    carry that static selection to every node: a selected variable whose later
    anchor falls below the cutoff stays penalized, and a declared extra that
    failed the static cutoff stays free even where a later anchor exceeds it.

    The real helper builds every model; the patch only replaces the selected
    (and, in the declared run, the extra) anchor entry per node so that the toy
    crosses the cutoff on purpose."""
    wfn, recipe, args = small_water
    omegas = list(args['quadrature'].frequencies)
    selected, extra = 'A_10_11c_A', 'A_00_10_A'
    build = refine.refinement_model
    seen, raise_extra = [], [False]

    def crossing(sites, anchors, **kwargs):
        node = omegas.index(kwargs['frequency_au'])
        anchors = [np.array(a, copy=True) for a in anchors]
        anchors[0][1, 2] = anchors[0][2, 1] = 2e-4 if node == 0 else 5e-5
        if node and raise_extra[0]:
            anchors[0][0, 1] = anchors[0][1, 0] = 3e-4
        model = build(sites, anchors, **kwargs)
        seen.append((node, model))
        return model

    monkeypatch.setattr(refine, 'refinement_model', crossing)

    def check(models, declared):
        static = set(models[0].parameter_labels)-set(models[0].unpenalized_variables)
        assert selected in static and extra not in static
        for node, model in enumerate(models):
            assert model.parameter_labels == models[0].parameter_labels
            assert set(model.parameter_labels)-set(model.unpenalized_variables) == static
            k = model.parameter_labels.index(selected)
            alpha = 2e-4 if node == 0 else 5e-5
            assert model.anchors[k] == alpha
            assert model.strengths[k] == refine.penalty_weight(weight_type=args['weight_type'],
                weight_coefficient=args['weight_coefficient'], alpha=alpha, frequency=omegas[node],
                rank1=1, rank2=1)
            assert model.strengths[k] > 0.0
            if declared:
                j = model.parameter_labels.index(extra)
                assert extra in model.unpenalized_variables
                assert (model.anchors[j], model.strengths[j]) == (0.0, 0.0)
        return static

    derived = driver.bounded_properties(wfn, recipe, **args, scratch_directory=tmp_path, log=StageLog(0))
    models = [r.model for r in derived.refinements]
    assert len(models) == len(omegas) >= 3
    static = check(models, False)
    seen.clear()
    raise_extra[0] = True
    declared = driver.bounded_properties(wfn, recipe, **args,
                                         declared_variables=models[0].parameter_labels+(extra,),
                                         scratch_directory=tmp_path, log=StageLog(0))
    explicit = [r.model for r in declared.refinements]
    assert extra in explicit[0].parameter_labels
    assert check(explicit, True) == static
    assert {node for node, _ in seen} == set(range(len(omegas)))
    assert not list(tmp_path.iterdir())

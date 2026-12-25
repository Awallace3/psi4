"""Owned distributed-moment contract; analytic DF-centre and fresh molecular ISA and MBIS -> LW -> PFIT -> C6."""
from dataclasses import replace
import hashlib
import json

import numpy as np
import pytest
import psi4
from psi4 import core
from psi4.driver.procrouting import isapol_df_multipoles as dfm
from psi4.driver.procrouting import isapol_distribution as dist
from psi4.driver.procrouting import isapol_native_partition as isa
from psi4.driver.procrouting.isapol_basis import BasisRecipe, ShellRecipe
from psi4.driver.procrouting.isapol_bounded_response import _Ledger, BoundedResources
from psi4.driver.procrouting.isapol_native import Quadrature
from psi4.driver.procrouting.isapol_logging import StageLog
from psi4.driver.procrouting.isapol_recipes import native_water_recipe


@pytest.fixture
def small_q():
    aux = BasisRecipe('s,p', 'unit primitive test', 'Cartesian', ((0., 0., 0.),),
                      (ShellRecipe(0, 0, (1.,), (1.,)), ShellRecipe(0, 1, (1.,), (1.,))))
    site = core.IsaMultipoleSite()
    site.label, site.origin, site.rank = 'X', [0., 0., 0.], 1
    return aux, [site], dist.analytic_df_moments(aux, [site], 1)


def test_df_contract_preserves_analytic_values_and_contraction(small_q):
    aux, sites, q = small_q
    old = dfm.analytic_df_centre_multipoles(aux, sites, 1)
    np.testing.assert_array_equal(q.values, old.values)
    fit = np.arange(12.).reshape(3, 4)
    np.testing.assert_array_equal(q.anchor_legs(fit), fit @ old.values.T)
    # Racah 10,11c,11s are z,x,y, unlike the AUX's x,y,z columns.
    assert np.argmax(abs(q.values[1, 1:])) == 2
    assert np.argmax(abs(q.values[2, 1:])) == 0
    assert np.argmax(abs(q.values[3, 1:])) == 1
    copied = replace(q, values=old.values)
    old.values[:] = 0.
    assert np.any(copied.values)
    q.validate_for(aux, sites, 1, 'arbitrary state: DF is density independent')


def resources():
    return BoundedResources(4*1024**3, 6_000_000_000_000, 64*1024**3)


def multipole_sites(recipe):
    sites = []
    for s in recipe.sites:
        site = core.IsaMultipoleSite()
        site.label, site.origin, site.rank = s.label, s.origin, 4
        sites.append(site)
    return sites


def isa_grid(molecule, radial, spherical):
    options = core.IsaGridOptions()
    options.radial_points, options.spherical_points = radial, spherical
    grid = core.IsaGrid(molecule.clone(), options)
    return np.column_stack((grid.x(), grid.y(), grid.z(), grid.w()))


@pytest.fixture(scope='module')
def molecular_water():
    # import psi4 sets one thread, so this runs serially whatever the runner's
    # OMP/MKL settings; memory is restored after the module.
    core.be_quiet()
    saved_memory = core.get_memory()
    psi4.set_memory('4 GiB')
    mol = psi4.geometry('''0 1
O 0 0 0
H -1.45365196 0 -1.12168732
H 1.45365196 0 -1.12168732
units bohr
symmetry c1
no_com
no_reorient
''')
    psi4.set_options({'basis': 'aug-cc-pvtz', 'puream': True, 'reference': 'rks',
        'scf_type': 'pk', 'e_convergence': 1e-12, 'd_convergence': 1e-12})
    energy, wfn = psi4.energy('pbe0', molecule=mol, return_wfn=True)
    recipe = native_water_recipe(mol)
    try:
        yield energy, wfn, recipe, isa_grid(mol, 100, 200)
    finally:
        psi4.set_memory(saved_memory, quiet=True)


WATER_ROUTE = dict(atomic_backend='BOUNDED_DF', preset='water', distribution='isa',
                   quadrature=Quadrature.from_casimir(core.CasimirGrid(2, .5)), npoints=64,
                   rank_limit=1, hydrogen_rank_limit=1, localization_rank_limit=2,
                   weight_type=4, weight_coefficient=1e-5, max_order=6)


@pytest.mark.parametrize('qgrid', [(200, 590), (300, 974)])
def test_isa_molecular_properties(molecular_water, tmp_path, qgrid):
    energy, wfn, recipe, grid = molecular_water
    integration = isa_grid(wfn.molecule(), *qgrid)
    psi4.oeprop(wfn, 'ATOMIC_REFINED_DISPERSION', **WATER_ROUTE,
        partition_recipe=recipe, partition_grid=integration,
        auxiliary_recipe=recipe.auxiliary, response_grid=grid,
        resources=resources(), scratch_directory=tmp_path, log=StageLog(0))
    result = psi4.atomic_property_result(wfn)
    partition = result.provenance['partition']
    diagnostics = partition['diagnostics']
    assert partition['model'] == 'isa' and dist.ISA_EXPERIMENTAL in partition['provenance']
    assert diagnostics['status'] == 'experimental' and diagnostics['iteration_converged'] is True
    assert diagnostics['property_grid_convergence'] == 'not_established'
    assert diagnostics['q_shape'] == (75, 246)
    assert np.isfinite(diagnostics['q_charge_row_error'])
    assert diagnostics['max_delta'] <= 1e-9
    assert 1 < diagnostics['iterations'] < 120
    assert diagnostics['drho_metric_condition'] > 1e14  # limitation, not an accuracy certificate
    assert abs(diagnostics['grid_charge_error']) < 2e-5
    assert diagnostics['integration_grid_sha256'] == hashlib.sha256(integration.tobytes()).hexdigest()
    stages = [s['stage'] for s in result.resources['stages']]
    assert stages.index('ISA iteration and response-AUX Q') < stages.index('retained distributed moments')
    assert all(r.status == core.IsaPfitStatus.Solved for r in result.refinements)
    assert max(d['response_residual'] for d in result.diagnostics) < 1e-10
    assert max(d['localization_residual'] for d in result.diagnostics) < 1e-6
    assert not list(tmp_path.iterdir())
    c6 = [c.value for pair in result.dispersion.pairs for c in pair.coefficients]
    assert np.isfinite(c6).all() and min(c6) > 0
    # Each explicitly declared quadrature has its own regression. They differ
    # by up to 2.5e-4 relative in C6; passing LW is not quadrature convergence.
    oo, oh, hh = ((24.01768063, 4.07528415, .70069657) if qgrid == (200, 590)
                  else (24.01972453, 4.07494578, .70052119))
    np.testing.assert_allclose(c6, [oo, oh, oh, oh, hh, hh, oh, hh, hh], rtol=2e-6)
    if qgrid == (200, 590):
        gold = np.array(
            [7.00509272, 6.89215490, 7.41700397, 2.26077379, .00155196, .78850087, .86528699])
        parameters = np.asarray(result.refinements[0].parameters)
        others = [0, 1, 2, 3, 5, 6]
        np.testing.assert_allclose(parameters[others], gold[others], rtol=2e-6, atol=2e-7)
        # Index 4, H1_10_11c_A (bohr^3), is the small off-diagonal H dipole
        # polarizability; it does not enter C6. It moves 2e-7 to 5e-7 absolute
        # with the MKL path downstream of Q, so it has an empirical absolute band
        # (one host, oneMKL, OFF/COMPATIBLE), not an accuracy statement.
        assert abs(parameters[4] - gold[4]) <= 1e-6
    print('MOLECULAR_EVIDENCE', json.dumps(dict(energy=energy, partition=diagnostics,
        response=result.diagnostics, c6=c6,
        static_parameters=result.refinements[0].parameters,
        resources=result.resources)))


def test_final_tails_on_a_different_response_aux(molecular_water, monkeypatch):
    _, wfn, recipe, grid = molecular_water
    # Different function space and dimension, not a renamed density AUX.
    auxiliary = replace(recipe.auxiliary, name='response s,p subset',
                        shells=tuple(s for s in recipe.auxiliary.shells if s.l <= 1))
    original_partition, original_sample = isa.native_partition, isa.final_shape_samples
    captured = {}
    def partition(*args, **kwargs):
        assert kwargs['build_multipoles'] is False
        result = original_partition(*args, **kwargs)
        assert result.q is None and result.shape_samples == () and result.converged
        captured['partition'] = result
        return result
    def sample(shapes, state, sites, points, *, tails):
        result = captured['partition']
        fields = lambda values: [(t.defined, t.amplitude, t.exponent, t.cutoff) for t in values]
        assert fields(tails) == fields(result.trajectory.final_tails)
        assert fields(tails) != fields(result.trajectory.state.tails)
        values = original_sample(shapes, state, sites, points, tails=tails)
        captured['samples'] = values
        return values
    monkeypatch.setattr(isa, 'native_partition', partition)
    monkeypatch.setattr(isa, 'final_shape_samples', sample)
    caller_grid = grid.copy()
    q = dist.isa_moments(wfn, recipe, auxiliary, multipole_sites(recipe), 1,
        caller_converged=True, integration_grid=caller_grid, ledger=_Ledger(resources()))
    assert q.values.shape == (12, auxiliary.build('MolecularAux').nfunction)
    assert q.values.shape[1] != recipe.auxiliary.build('MolecularAux').nfunction
    assert q.auxiliary_sha256 != dict(q.diagnostics)['density_auxiliary_sha256']
    # The producer owns its grid and Q: mutating the caller grid afterwards
    # changes neither the returned Q nor its recorded grid identity.
    before = q.values.copy()
    caller_grid[:] = 0.
    np.testing.assert_array_equal(q.values, before)
    assert dict(q.diagnostics)['integration_grid_sha256'] == hashlib.sha256(grid.tobytes()).hexdigest()
    total = np.sum(captured['samples'], axis=0)
    valid = abs(total) > recipe.controller.density_cutoff
    ratios = np.asarray(captured['samples'])[:, valid]/total[valid]
    np.testing.assert_allclose(ratios.sum(axis=0), 1., atol=3e-16)
    # Molecular charge and z,x,y dipoles on the SAME full quadrature, including
    # the native denominator exclusion; no analytic-integral parity assumption.
    points, weights = grid[valid, :3], grid[valid, 3]
    chi = np.asarray(auxiliary.build('MolecularAux').evaluate(points.tolist()))
    global_q = np.column_stack((np.ones(len(points)), points[:, [2, 0, 1]])).T @ (weights[:, None]*chi)
    translate = np.zeros((4, 12))
    for a, origin in enumerate(q.origins_bohr):
        translate[:, 4*a:4*a+4] = np.eye(4)
        translate[1:, 4*a] = np.asarray(origin)[[2, 0, 1]]
    np.testing.assert_allclose(translate @ q.values, global_q, atol=2e-10, rtol=2e-12)


def test_isa_tail_fit_policy_water_trajectories(molecular_water):
    """Default vs opt-in gated tail fitting on the 1e-6 tail-activation water recipe.

    Tails at 1.5 x Bragg-Slater. The default refits every step (53 steps). The
    opt-in 'when_enabled' policy fits only when the entering tail fix is on and
    keeps the last tails otherwise (49 steps, as in CamCASP's run of this
    recipe). Iteration counts and flag sequences come from the native Psi4
    trajectories in the diagnostic evidence, not from CamCASP output.
    """
    _, wfn, recipe, _ = molecular_water
    sites = tuple(replace(s, tail_cutoff=1.5*core.isapol_slater_radius(int(wfn.molecule().Z(i))))
                  for i, s in enumerate(recipe.sites))
    runs = {}
    for policy in ('always', 'when_enabled'):
        controller = replace(recipe.controller, tail_activation=1e-6, tail_fit_policy=policy)
        r = isa.native_partition(wfn, replace(recipe, sites=sites, controller=controller),
                                 caller_converged=True, build_multipoles=False)
        assert r.converged and f'tail fit policy {policy}' in r.provenance
        runs[policy] = r.trajectory
    flags = {p: ''.join(str(int(h.next.apply_tails)) for h in t.history) for p, t in runs.items()}
    assert flags['always'] == '00000000000000100000' + '1' * 33
    assert flags['when_enabled'] == '00000000000000110000' + '1' * 29
    always, gated = runs['always'].history, runs['when_enabled'].history
    # First activation (step 16): the default consumes a tail fitted at step 15;
    # the gated run has none defined yet, clips, and fits its first tail.
    assert always[15].raw_sweep.clipped_shape_points[0] == 0
    assert gated[15].raw_sweep.clipped_shape_points[0] > 0
    assert [f.status for f in gated[14].tail_fits] == ['skipped_tail_fix_off'] * 3
    assert not any(t.defined for t in gated[14].next.tails)
    assert all(f.status == 'fitted' for f in gated[15].tail_fits)
    np.testing.assert_allclose([always[15].next.max_delta, gated[15].next.max_delta],
                               [1.104572e-4, 4.286127e-7], rtol=1e-3)
    # Off steps 18-21 keep the step-17 tail; the final refit is separate in both.
    for k in range(17, 21):
        assert [f.status for f in gated[k].tail_fits] == ['skipped_tail_fix_off'] * 3
        assert [t.amplitude for t in gated[k].next.tails] == [t.amplitude for t in gated[16].next.tails]
    for t in runs.values():
        assert all(f.status == 'fitted' for f in t.final_tail_fits)


def test_isa_fixed_point_solve_is_start_independent(molecular_water):
    """The Anderson route reaches the fixed point: two entry states give the same
    charges, and further plain sweeps leave them there. The published stop does not."""
    _, wfn, recipe, _ = molecular_water
    sites = tuple(replace(s, tail_cutoff=1.5*core.isapol_slater_radius(int(wfn.molecule().Z(i))))
                  for i, s in enumerate(recipe.sites))
    solved = replace(recipe, sites=sites, controller=replace(
        recipe.controller, tail_fit_policy='when_enabled', anderson_depth=10))

    def charges(run, state):
        return np.array(run.controller.step(state).shape_charges)

    # The solve is entered from two different states of the opening recurrence.
    runs = [isa.native_partition(wfn, replace(solved, controller=replace(solved.controller, anderson_start=start)),
                                 caller_converged=True, build_multipoles=False) for start in (12, 20)]
    final = []
    for run in runs:
        assert run.converged and run.trajectory.state.iteration < 45
        state = run.trajectory.state
        state.converged = False
        state.iteration = 0
        first = charges(run, state)
        for _ in range(20):
            state = run.controller.step(state).next
            state.converged = False
            state.active_w_eps, state.active_positive_lambda = solved.controller.w_eps, solved.controller.positive_lambda
            state.apply_tails = True
        np.testing.assert_allclose(charges(run, state), first, rtol=0, atol=2e-5)
        final.append(first)
    np.testing.assert_allclose(final[1], final[0], rtol=0, atol=2e-5)
    published = isa.native_partition(wfn, replace(recipe, sites=sites), caller_converged=True, build_multipoles=False)
    assert np.abs(np.array(published.trajectory.history[-1].shape_charges) - final[0]).max() > 5e-5


def test_coarse_q_grid_sum_rule_defect_is_reported_not_fatal(molecular_water, tmp_path):
    """The coarse Q grid's charge-flow sum-rule defect (Q quadrature) exceeds 1e-6: it is
    warned about and published as QCVariables; LW's own residuals stay gated at 1e-6."""
    _, wfn, recipe, grid = molecular_water
    psi4.oeprop(wfn, 'ATOMIC_REFINED_DISPERSION', **WATER_ROUTE,
        partition_recipe=recipe, partition_grid=grid, response_grid=grid,
        auxiliary_recipe=recipe.auxiliary,
        resources=resources(), scratch_directory=tmp_path, log=StageLog(0))
    result = psi4.atomic_property_result(wfn)
    defects = [d['input_sum_rule_defect'] for d in result.diagnostics]
    assert max(defects) > 1e-6
    assert all(d['localization_residual'] <= 1e-6 for d in result.diagnostics)
    assert wfn.variable('ISAPOL LW INPUT SUM RULE DEFECT') == max(defects)
    assert wfn.variable('ISAPOL LW INPUT SUM RULE DEFECTS').np.tolist() == [defects]
    assert wfn.variable('ISAPOL LW LOCAL CHARGE DEFECT') == max(
        d['local_charge_defect'] for d in result.diagnostics)


# MBIS: native all-shell proatoms feed the same response -> LW -> PFIT -> C6 stages.
MBIS_OPTIONS = {'mbis_radial_points': 75, 'mbis_spherical_points': 302,
                'mbis_pruning_scheme': 'robust', 'mbis_d_convergence': 1e-8, 'mbis_maxiter': 500}


def clear_mbis(wfn):
    for name in list(wfn.scalar_variables()):
        if name.startswith('MBIS'):
            wfn.del_scalar_variable(name)
    for name in list(wfn.array_variables()):
        if name.startswith('MBIS'):
            wfn.del_array_variable(name)


@pytest.fixture
def mbis_water(molecular_water):
    """Shared SCF with no MBIS state before or after, and declared MBIS options.

    MBIS reads, but never writes, the density; the seal check proves it is unchanged.
    conftest restores options after every test.
    """
    wfn = molecular_water[1]
    state = dist_state(wfn)
    clear_mbis(wfn)
    psi4.set_options(MBIS_OPTIONS)
    yield molecular_water
    clear_mbis(wfn)
    assert dist_state(wfn) == state


def dist_state(wfn):
    from psi4.driver.procrouting.isapol_native import _context
    return _context(wfn)


def mbis_q(wfn, auxiliary, sites, rank, grid, budget=None):
    return dist.mbis_moments(wfn, auxiliary, sites, rank, caller_converged=True,
                             integration_grid=grid, ledger=_Ledger(budget or resources()))


def rank1_sites(recipe):
    sites = multipole_sites(recipe)
    for s in sites:
        s.rank = 1
    return sites


def test_mbis_all_shell_weights_and_q(mbis_water, monkeypatch):
    _, wfn, recipe, grid = mbis_water
    monkeypatch.setattr(isa, 'native_partition', lambda *a, **k: pytest.fail('MBIS ran ISA'))
    # A response AUX with a different function space from any density-fit AUX.
    auxiliary = replace(recipe.auxiliary, name='response s,p subset',
                        shells=tuple(s for s in recipe.auxiliary.shells if s.l <= 1))
    sites = rank1_sites(recipe)
    caller_grid = grid.copy()
    q = mbis_q(wfn, auxiliary, sites, 1, caller_grid)
    counts, populations, widths = (wfn.array_variable(n).np.copy() for n in dist.MBIS_SNAPSHOT)
    np.testing.assert_array_equal(counts[:, 0], [2, 1, 1])
    diagnostics = dict(q.diagnostics)
    assert diagnostics['shell_counts'] == (2, 1, 1)
    np.testing.assert_array_equal(diagnostics['shell_widths_bohr'], widths)
    np.testing.assert_array_equal(diagnostics['shell_populations'], populations)
    assert diagnostics['excluded_denominators'] == diagnostics['negative_ratios'] == (0, 0, 0)
    assert diagnostics['denominator_cutoff'] == 0.
    assert diagnostics['weight_sum_error'] < 1e-15
    assert dict(diagnostics['native_options'])['MBIS_SPHERICAL_POINTS'] == 302
    assert dict(diagnostics['native_grid_options'])['DFT_NUCLEAR_SCHEME'] == 'TREUTLER'
    assert q.model == 'mbis' and q.state_sha256 == dist_state(wfn)
    assert q.values.shape == (12, auxiliary.build('MolecularAux').nfunction) and not q.values.flags.writeable
    q.validate_for(auxiliary, sites, 1, dist_state(wfn))
    # Owned: later caller-grid or wavefunction-variable changes alter neither Q
    # nor its recorded identities.
    before = q.values.copy()
    caller_grid[:] = 0.
    wfn.array_variable('MBIS SHELL WIDTHS').np[:] = 1.
    np.testing.assert_array_equal(q.values, before)
    assert diagnostics['integration_grid_sha256'] == hashlib.sha256(grid.tobytes()).hexdigest()
    np.testing.assert_array_equal(dict(q.diagnostics)['shell_widths_bohr'], widths)

    # Independent linear-domain proatoms from the published arrays, every shell.
    points, weights = grid[:, :3], grid[:, 3]
    geometry = wfn.molecule().geometry().np
    distance = np.linalg.norm(points[None] - geometry[:, None], axis=2)
    def proatoms(shells):
        return np.array([sum(populations[a, s]*np.exp(-distance[a]/widths[a, s])/(8*np.pi*widths[a, s]**3)
                             for s in shells(a)) for a in range(3)])
    rho = proatoms(lambda a: range(int(counts[a, 0])))
    total = rho.sum(axis=0)
    valid = total > 1e-300
    chi = np.asarray(auxiliary.build('MolecularAux').evaluate(points.tolist()))
    # Where the linear sum underflows, every AUX function has vanished too.
    assert np.abs(chi[~valid]).max(initial=0.) < 1e-100
    def direct(rho):
        share = rho[:, valid]/rho[:, valid].sum(axis=0)
        rows = []
        for a in range(3):
            r = points[valid] - geometry[a]
            harmonics = np.column_stack((np.ones(valid.sum()), r[:, [2, 0, 1]]))  # Racah 00,10,11c,11s
            rows.append(harmonics.T @ ((weights[valid]*share[a])[:, None]*chi[valid]))
        return np.vstack(rows)
    np.testing.assert_allclose(q.values, direct(rho), atol=1e-12, rtol=1e-10)
    # Site charge and z,x,y dipole rows translate back to the molecular moments
    # on the same quadrature: the weights partition unity.
    global_q = np.column_stack((np.ones(len(points)), points[:, [2, 0, 1]])).T @ (weights[:, None]*chi)
    translate = np.zeros((4, 12))
    for a, origin in enumerate(q.origins_bohr):
        translate[:, 4*a:4*a+4] = np.eye(4)
        translate[1:, 4*a] = np.asarray(origin)[[2, 0, 1]]
    np.testing.assert_allclose(translate @ q.values, global_q, atol=2e-10, rtol=2e-12)
    # A valence-only model is a different Q (observed 7.7e-4), far outside the match above.
    valence = proatoms(lambda a: [int(counts[a, 0]) - 1])
    assert np.abs(direct(valence) - q.values).max() > 1e-4


def test_mbis_log_domain_tail():
    snapshot = dict(counts=(2, 1), populations=((2., 6.), (1.,)), widths_bohr=((.05, .4), (.3,)))
    origins = ((0., 0., 0.), (0., 0., 2.))
    far = np.array([[0., 0., 1e3], [0., 0., -1e4], [1e5, 0., 0.]])
    logs = dist.mbis_log_proatoms(snapshot, origins, far)
    assert np.isfinite(logs).all()
    with np.errstate(under='ignore'):
        assert np.all(np.exp(logs) == 0)  # the linear stockholder ratio would be 0/0 here
    shares = np.exp(logs - logs.max(axis=0))
    shares /= shares.sum(axis=0)
    np.testing.assert_array_equal(shares[0], 1.)  # the most diffuse shell owns the far tail
    near = np.array([[0., 0., 1.]])
    expected = [np.log(2/(8*np.pi*.05**3)*np.exp(-1/.05) + 6/(8*np.pi*.4**3)*np.exp(-1/.4)),
                np.log(1/(8*np.pi*.3**3)*np.exp(-1/.3))]
    np.testing.assert_allclose(dist.mbis_log_proatoms(snapshot, origins, near)[:, 0], expected, rtol=1e-14)


MBIS_ROUTE = dict(WATER_ROUTE, distribution='mbis')


def test_mbis_molecular_properties(mbis_water, tmp_path):
    energy, wfn, recipe, grid = mbis_water
    # 100x200 has a reported (not gated) LW sum-rule defect (test above); 200x590 is the declared
    # acceptance Q grid.
    integration = isa_grid(wfn.molecule(), 200, 590)
    psi4.oeprop(wfn, 'ATOMIC_REFINED_DISPERSION', **MBIS_ROUTE, partition_grid=integration,
        auxiliary_recipe=recipe.auxiliary, response_grid=grid,
        resources=resources(), scratch_directory=tmp_path, log=StageLog(0))
    result = psi4.atomic_property_result(wfn)
    partition = result.provenance['partition']
    diagnostics = partition['diagnostics']
    assert partition['model'] == 'mbis' and 'MBIS_SPHERICAL_POINTS=302' in partition['provenance']
    assert diagnostics['q_shape'] == (75, 246) and diagnostics['shell_counts'] == (2, 1, 1)
    assert diagnostics['excluded_denominators'] == diagnostics['negative_ratios'] == (0, 0, 0)
    assert diagnostics['density_residual'] < 1e-8 and 1 <= diagnostics['iterations'] < 500
    assert abs(diagnostics['grid_electrons'] - 10) < 1e-6
    assert diagnostics['q_charge_row_error'] < 2e-7
    assert diagnostics['integration_grid_sha256'] == hashlib.sha256(integration.tobytes()).hexdigest()
    stages = [s['stage'] for s in result.resources['stages']]
    assert (stages.index('native MBIS partition') < stages.index('MBIS stockholder response-AUX Q')
            < stages.index('retained distributed moments') < stages.index('native factors'))
    assert all(r.status == core.IsaPfitStatus.Solved for r in result.refinements)
    assert max(d['response_residual'] for d in result.diagnostics) < 1e-10
    assert max(d['localization_residual'] for d in result.diagnostics) < 1e-6
    assert not list(tmp_path.iterdir())
    c6 = [c.value for pair in result.dispersion.pairs for c in pair.coefficients]
    # Later nodes penalize the static node's selection (CamCASP's sweep): at the
    # last node H1_10_11c_A's anchor (1.9e-6) is within the cutoff but stays
    # penalized. The per-node cutoff rule this replaced left it free and gave
    # 25.66199432, 3.79986053, .56625895.
    oo, oh, hh = 25.66224939, 3.79969683, .56621263
    np.testing.assert_allclose(c6, [oo, oh, oh, oh, hh, hh, oh, hh, hh], rtol=2e-6)
    np.testing.assert_allclose(result.refinements[0].parameters,
        [7.30577867, 7.19150699, 7.71292004, 2.08822061, -.00364998, .65936187, .71967940],
        rtol=2e-6, atol=1e-6)
    # Equality that is expected: a fresh native retry reproduces the consumed Q bitwise.
    retry = mbis_q(wfn, recipe.auxiliary, multipole_sites(recipe), 4, integration)
    assert hashlib.sha256(retry.values.tobytes()).hexdigest() == partition['q_sha256']
    print('MBIS_MOLECULAR_EVIDENCE', json.dumps(dict(energy=energy, partition=diagnostics,
        response=result.diagnostics, c6=c6, static_parameters=result.refinements[0].parameters,
        resources=result.resources)))

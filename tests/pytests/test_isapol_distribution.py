"""Owned distributed-moment contract; analytic DF-centre and fresh molecular ISA."""
from dataclasses import replace
import hashlib

import numpy as np
import pytest
import psi4
from psi4 import core
from psi4.driver.procrouting import isapol_df_multipoles as dfm
from psi4.driver.procrouting import isapol_distribution as dist
from psi4.driver.procrouting import isapol_native_partition as isa
from psi4.driver.procrouting.isapol_basis import BasisRecipe, ShellRecipe
from psi4.driver.procrouting.isapol_bounded_response import _Ledger, BoundedResources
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

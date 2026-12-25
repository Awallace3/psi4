# Copyright (c) 2007-2026 The Psi4 Developers.
# SPDX-License-Identifier: LGPL-3.0-only
"""Bounded response runner: reference H2H1 primitives and the explicit native FDDS branch.

Small independent identities, not large reference fixtures. No PFIT, LW,
dispersion or ISA code is used; toy admissions are not molecular acceptance.
"""
from fractions import Fraction
import itertools
import math
import weakref
import numpy as np
import pytest
from psi4 import core
from psi4.driver.procrouting import isapol_bounded_response as backend


def ledger():
    return backend._Ledger(backend.BoundedResources(512*1024**2, 6_000_000_000_000, 64*1024**3))


def _factor_action(gaps, oo, ov, dual_ov, dual_vv, exchange, rhs, first):
    """Matrix-free H1 (first) or H2 action, one RHS column and AUX row at a time; rows a*nocc+i."""
    nocc, nvir = ov.shape[1:]
    result = gaps[:, None]*rhs
    for col in range(rhs.shape[1]):
        z = rhs[:, col].reshape(nvir, nocc).T
        accum = np.zeros((nocc, nvir))
        for p in range(len(ov)):
            if first:
                accum += 4*ov[p]*np.sum(dual_ov[p]*z)
            x = (oo[p] @ z) @ dual_vv[p].T
            y = (ov[p] @ z.T) @ dual_ov[p]
            accum -= exchange*(x+y if first else x-y)
        result[:, col] += accum.T.reshape(-1)
    return result


@pytest.mark.parametrize('exchange', [0., .25, 1.])
def test_exchange_indexing_matches_independent_factor_actions(exchange):
    rng = np.random.default_rng(818)
    oo, ov, dual, vv = [rng.normal(size=shape) for shape in
                        [(5, 2, 2), (5, 2, 3), (5, 2, 3), (5, 3, 3)]]
    gaps = np.arange(1., 7.)
    h1 = _factor_action(gaps, oo, ov, dual, vv, exchange, np.eye(6), True)
    h2 = _factor_action(gaps, oo, ov, dual, vv, exchange, np.eye(6), False)
    v, y = backend._gram_terms(ov, dual)
    x = backend._exchange_x(oo, [vv.reshape(5, 9)[:, :4], vv.reshape(5, 9)[:, 4:]], 3)
    np.testing.assert_allclose(np.diag(gaps)+4*v-exchange*(x+y), h1, atol=1e-13)
    np.testing.assert_allclose(np.diag(gaps)-exchange*(x-y), h2, atol=1e-13)


@pytest.mark.parametrize('omega', [0., .7])
def test_response_uses_distinct_target_and_anchor_legs(tmp_path, omega):
    store = backend._Store(tmp_path, ledger())
    rng = np.random.default_rng(231)
    a, b = rng.normal(size=(6, 6)), rng.normal(size=(6, 6))
    h1, h2 = a.T@a+np.eye(6), b.T@b+np.eye(6)
    d, anchor = rng.normal(size=(6, 4)), rng.normal(size=(6, 3))
    for name, value in [('h1', h1), ('h2', h2), ('target', d), ('anchor', anchor)]:
        store.save(name, value)
    response = backend._H2H1Response(store, (4, 2, 3), 3)
    try:
        coefficient, raw, residual = response.solve(omega)
    finally:
        response.close()
    effective = h1+omega**2*np.linalg.inv(h2)
    np.testing.assert_allclose(coefficient, -4*d.T@np.linalg.solve(effective, d), atol=1e-12)
    np.testing.assert_allclose(raw, 4*anchor.T@np.linalg.solve(effective, anchor), atol=1e-12)
    assert residual < 1e-12
    assert backend._stability(store, 6)['h1']['minimum_symmetric_eigenvalue'] > 0


def test_minimum_eigenvalue_finds_modes_orthogonal_to_symmetric_starts():
    n = 120
    q, _ = np.linalg.qr(np.random.default_rng(3).normal(size=(n, n)))
    q[:, 0] -= q[:, 0].mean()  # lowest mode orthogonal to the all-ones vector
    q, _ = np.linalg.qr(q)
    values = np.linspace(.2, 30., n)
    a = (q*values)@q.T
    a = (a+a.T)*.5
    assert abs(backend._minimum_eigenvalue(a)-values[0]) < 1e-12
    assert backend._minimum_eigenvalue(a-.3*np.eye(n)) <= 0


def _aux_basis(centres, shells, representation=core.IsaBasisRepresentation.Cartesian):
    """Unit-exponent, unit-coefficient AUX shells given as (centre, l)."""
    data = []
    for centre, l in shells:
        shell = core.IsaGaussianShell()
        shell.centre, shell.l, shell.exponents, shell.coefficients = centre, l, [1.], [1.]
        data.append(shell)
    return core.IsaExplicitBasis(core.IsaBasisRole.MolecularAux, representation, centres, data)


def _slater_pw92_fxc(rho):
    """Independent unpolarized Slater + PW92 kernel, analytic in rs.

    f_c = rs/(9*rho) * (rs*e_c''(rs) - 2*e_c'(rs)), original PW92 table-I A
    (also CamCASP dft_Sx_PW92c.F90:147); .0310907 belongs to the modified
    parameterization, not XC_LDA_C_PW.
    """
    rs = (3/(4*np.pi*rho))**(1/3)
    A, alpha = .031091, .21370
    b1, b2, b3, b4 = 7.5957, 3.5876, 1.6382, .49294
    q = 2*A*(b1*np.sqrt(rs)+b2*rs+b3*rs**1.5+b4*rs**2)
    dq = 2*A*(b1/(2*np.sqrt(rs))+b2+1.5*b3*np.sqrt(rs)+2*b4*rs)
    ddq = 2*A*(-b1/(4*rs**1.5)+.75*b3/np.sqrt(rs)+2*b4)
    dl = -dq/(q*(q+1))
    ddl = -ddq/(q*(q+1))+dq**2*(2*q+1)/(q*q*(q+1)**2)
    de = -2*A*(alpha*np.log1p(1/q)+(1+alpha*rs)*dl)
    dde = -2*A*(2*alpha*dl+(1+alpha*rs)*ddl)
    return -(3/np.pi)**(1/3)/3*rho**(-2/3) + rs/(9*rho)*(rs*dde-2*de)


@pytest.mark.parametrize('cutoff', [0., np.exp(-2.), np.nextafter(np.exp(-2.), np.inf)])
def test_kernel_floors_caps_and_screens_the_full_grid(cutoff):
    """Every grid row enters; the mask keeps shell pairs at exactly the cutoff."""
    from psi4.driver.procrouting.isapol_native_propagator import KernelSmoothing
    # Equal unit exponents: the normalized-s screen of the pair is exp(-R**2/2).
    aux = _aux_basis([[0., 0., 0.], [2., 0., 0.]], [(0, 0), (1, 0)])
    grid = np.array([[0., 0., 0., .2], [.5, .1, 0., .3], [1., 0., .2, .4],
                     [2., 0., 0., .1], [3.5, 0., 0., .25]])
    density = np.array([.3, -.05])
    smoothing = KernelSmoothing(1e-3, 2., .1, .1, 'CONSTANT')
    chi = np.asarray(aux.evaluate(grid[:, :3].tolist()))
    rho = chi @ density
    assert (rho < smoothing.rho_epsilon).any()  # negative rows are floored, not dropped
    fxc = _slater_pw92_fxc(np.maximum(rho, smoothing.rho_epsilon))
    assert (np.abs(fxc) > smoothing.f_max).any()  # and the cap is active
    expected = chi.T @ ((grid[:, 3]*np.clip(fxc, -smoothing.f_max, smoothing.f_max))[:, None]*chi)
    if cutoff > np.exp(-2.):
        expected[0, 1] = expected[1, 0] = 0.
    actual = backend._kernel(aux, density, grid, smoothing, cutoff, ledger())
    np.testing.assert_allclose(actual, expected, rtol=1e-11, atol=1e-13)


@pytest.mark.parametrize('representation,widths', [
    (core.IsaBasisRepresentation.Cartesian, [1, 15, 6, 3]),
    (core.IsaBasisRepresentation.Spherical, [1, 9, 5, 3])])
def test_kernel_screens_whole_mixed_shell_blocks(representation, widths):
    from psi4.driver.procrouting.isapol_native_propagator import KernelSmoothing
    centres = np.array([[0., 0., 0.], [6., 0., 0.], [1., 0., 0.]])
    sites = [0, 1, 0, 2]
    aux = _aux_basis(centres.tolist(), list(zip(sites, [0, 4, 2, 1])), representation)
    grid = np.array([[0., .2, .3, .1], [.5, .1, 0., .3], [1., 0., .2, .4], [2., .1, 0., .1],
                     [6., .3, .2, .2], [5., .1, -.1, .3], [1., -.2, .4, .5]])
    density = np.linspace(.1, 2., sum(widths))
    smoothing = KernelSmoothing(1e-3, 400., .1, .1, 'CONSTANT')
    chi = np.asarray(aux.evaluate(grid[:, :3].tolist()))
    fxc = _slater_pw92_fxc(np.maximum(chi @ density, smoothing.rho_epsilon))
    expected = chi.T @ ((grid[:, 3]*np.clip(fxc, -400., 400.))[:, None]*chi)
    offsets = np.cumsum([0]+widths)
    for i, j in itertools.product(range(4), repeat=2):
        distance = centres[sites[i]]-centres[sites[j]]
        if np.exp(-distance @ distance/2) < np.exp(-2.):
            expected[offsets[i]:offsets[i+1], offsets[j]:offsets[j+1]] = 0.
    actual = backend._kernel(aux, density, grid, smoothing, np.exp(-2.), ledger())
    np.testing.assert_allclose(actual, expected, rtol=1e-11, atol=1e-12)


GEOMETRIES = {'water': 'O 0 0 0\nH .757 0 .586\nH -.757 0 .586',
              'ammonia': 'N 0 0 .116\nH 0 .939 -.271\nH .813197854 -.4695 -.271\nH -.813197854 -.4695 -.271'}


def _recipe(molecule, name='aug-cc-pVTZ-RI', representation='Cartesian'):
    """Declared AUX recipe from a Psi4 shipped basis (Psi4 primitive data)."""
    from psi4.driver.procrouting.isapol_basis import BasisRecipe, ShellRecipe
    basis = core.BasisSet.build(molecule, 'DF_BASIS_SCF', name, puream=0)
    shells = []
    for i in range(basis.nshell()):
        s = basis.shell(i)
        shells.append(ShellRecipe(int(basis.shell_to_center(i)), int(s.am),
            tuple(s.exp(k) for k in range(s.nprimitive)), tuple(s.coef(k) for k in range(s.nprimitive))))
    return BasisRecipe(name, 'Psi4 shipped basis', representation, tuple(map(tuple, molecule.geometry().np)),
                       tuple(shells))


def _sites(molecule):
    sites = []
    for label, origin in zip(('A', 'H1', 'H2', 'H3'), molecule.geometry().np):
        site = core.IsaMultipoleSite()
        site.label, site.origin, site.rank = label, list(origin), 4
        sites.append(site)
    return sites


def _resources(max_bytes=512*1024**2, max_work=6_000_000_000_000, max_io_bytes=64*1024**3):
    return backend.BoundedResources(max_bytes, max_work, max_io_bytes)


def _response_args(molecule, radial=20, spherical=50):
    from psi4.driver.procrouting.isapol_native import Quadrature
    from psi4.driver.procrouting.isapol_native_propagator import KernelSmoothing
    options = core.IsaGridOptions()
    options.radial_points, options.spherical_points = radial, spherical
    grid = core.IsaGrid(molecule.clone(), options)
    return dict(caller_converged=True, quadrature=Quadrature.from_casimir(core.CasimirGrid(2, .5)),
                response_grid=np.column_stack((grid.x(), grid.y(), grid.z(), grid.w())),
                smoothing=KernelSmoothing(1e-8, 1000., .01, 1., 'FD'), shell_cutoff=1e-7,
                charge_penalty=1000., anchor_metric_damping=.0005, resources=_resources(), scf_correction='NONE')


def _pbe0(geometry, options):
    import psi4
    core.be_quiet()
    core.clean_options()
    molecule = psi4.geometry(geometry)
    psi4.set_options(options)
    _, wfn = psi4.energy('pbe0', molecule=molecule, return_wfn=True)
    return wfn


TOY = {'basis': 'sto-3g', 'reference': 'rks', 'scf_type': 'pk', 'e_convergence': 1e-10, 'd_convergence': 1e-10,
       'dft_radial_points': 50, 'dft_spherical_points': 110}


@pytest.fixture(scope='module', params=('water', 'ammonia'))
def small_water(request):
    """Response-only toy: PBE0/sto-3g, declared Cartesian aug-cc-pVTZ-RI AUX, rank-4 DF-centre sites."""
    wfn = _pbe0('0 1\n'+GEOMETRIES[request.param]+'\nsymmetry c1\nno_com\nno_reorient', TOY)
    molecule = wfn.molecule()
    return wfn, _recipe(molecule), dict(_response_args(molecule), sites=_sites(molecule))


def _runner(wfn, recipe, args, tmp_path, **extra):
    keys = ('caller_converged', 'quadrature', 'response_grid', 'smoothing', 'shell_cutoff',
            'charge_penalty', 'anchor_metric_damping', 'resources', 'scf_correction')
    keywords = {k: args[k] for k in keys}
    keywords.update(extra)
    return backend.BoundedResponse(wfn, recipe, args['sites'], scratch_directory=tmp_path, **keywords)


def _fdds(**extra):
    return dict(response='native_fdds', fdds=backend.NativeFDDSOptions(1, 1 << 30), **extra)


def _nothing_left(path):
    return not list(path.iterdir())


# ---------------------------------------------------------------- reference H2H1 runner ----

@pytest.mark.parametrize('small_water', ['water'], indirect=True)
def test_response_runner_lifecycle_and_owned_results(small_water, tmp_path):
    from psi4.driver.procrouting.isapol_distribution import analytic_df_moments
    wfn, recipe, args = small_water
    frequencies = args['quadrature'].frequencies
    runner = _runner(wfn, recipe, args, tmp_path)
    assert runner.response == 'reference_h2h1' and runner.lw_residual_policy == 'reported_input_sum_rule'
    with runner as response:
        assert len(list(tmp_path.iterdir())) == 1
        produced = []
        def provider(ledger):
            q = analytic_df_moments(recipe, response.sites, 4)
            produced.append(weakref.ref(q))
            return q
        response.prepare(provider)
        assert produced[0]() is None  # the runner held the only Q reference
        solved = [response.solve(omega) for omega in frequencies]
        response.release()
    assert _nothing_left(tmp_path)
    p, q = response.dimensions[0], 25*len(args['sites'])
    assert response.partition['model'] == 'df_centre_analytic'
    for omega, result in zip(frequencies, solved):
        assert result.frequency == omega and result.model == response.model and result.diagnostics == ()
        assert result.target_response.shape == (p, p) and result.nonlocal_response.shape == (q, q)
        assert np.isfinite(result.nonlocal_response).all() and result.residual < 1e-10


# ---------------------------------------------------------------- native FDDS bridge and algebra ----

def _raw_metric(primary, raw):
    """Independent Libint J_raw over the bridge basis (MintsHelper of another basis; see native_auxiliary)."""
    zero = core.BasisSet.zero_ao_basis_set()
    return np.asarray(core.MintsHelper(primary).ao_eri(raw, zero, raw, zero)).reshape(raw.nbf(), raw.nbf())


@pytest.mark.parametrize('representation,shape', [(core.IsaBasisRepresentation.Cartesian, (35, 35)),
                                                  (core.IsaBasisRepresentation.Spherical, (25, 35))])
@pytest.mark.parametrize('small_water', ['water'], indirect=True)
def test_native_auxiliary_bridge_reproduces_the_declared_metric(small_water, representation, shape):
    wfn = small_water[0]
    centres = np.asarray(wfn.molecule().geometry()).tolist()
    aux = _aux_basis(centres, [(0, 0), (0, 1), (1, 2), (2, 3), (0, 4)], representation)
    provider = core.IsaAuxCoulomb(aux)
    raw, transform = provider.native_auxiliary()
    T = transform.to_array()
    assert T.shape == shape and not raw.has_puream() and raw.molecule().natom() == 3
    declared = np.asarray(provider.metric())
    np.testing.assert_allclose(T @ _raw_metric(wfn.basisset(), raw) @ T.T, declared,
                               rtol=0, atol=2e-14*np.abs(declared).max())
    # Fresh caller-owned copies: changing one returned map changes neither metric() nor a later map.
    transform.np[:] = 0.
    again = provider.native_auxiliary()[1].to_array()
    np.testing.assert_array_equal(again, T)
    np.testing.assert_array_equal(np.asarray(provider.metric()), declared)


@pytest.mark.parametrize('small_water', ['water'], indirect=True)
def test_native_plain_density_is_the_factor_density(small_water):
    from psi4.driver.procrouting.isapol_basis import adapt_main
    from psi4.driver.procrouting.isapol_native_factors import native_plain_df_operators, native_plain_density
    wfn, recipe = small_water[:2]
    auxiliary, main = recipe.build('MolecularAux'), adapt_main(wfn, caller_converged=True)
    coefficients = main.transform @ np.asarray(wfn.Ca())
    no = wfn.nalpha()
    ops = native_plain_df_operators(auxiliary, main.basis, coefficients, np.asarray(wfn.epsilon_a()).copy(),
                                    nocc=no, shell_count=len(recipe.shells), tile_columns=512)
    density, planned = native_plain_density(auxiliary, main.basis, coefficients, nocc=no,
                                            shell_count=len(recipe.shells))
    np.testing.assert_array_equal(density, ops.plain_density_coefficients)
    assert not density.flags.writeable and planned < ops.construction_planned_bytes


def _monomer(wfn, raw, transform, tmp_path, nthread=1):
    no = wfn.nalpha()
    C, eps = np.asarray(wfn.Ca()), np.asarray(wfn.epsilon_a())
    req = core.FDDS_Monomer.requirement(wfn.basisset(), raw, no, C.shape[1]-no, transform.rows(), True,
                                        'OUT_OF_CORE', nthread)
    return core.FDDS_Monomer(wfn.basisset(), raw, core.Matrix.from_array(C[:, :no]), core.Matrix.from_array(C[:, no:]),
                             core.Vector.from_array(eps[:no]), core.Vector.from_array(eps[no:]), True,
                             memory_bytes=req['memory_bytes'], disk_bytes=req['disk_bytes'],
                             scratch_dir=str(tmp_path), nthread=nthread, aux_transform=transform)


def _plain_operands(wfn, recipe):
    """Independent declared (P|ia) (runner MAIN-order factors), gaps and J from IsaAuxCoulomb."""
    from psi4.driver.procrouting.isapol_basis import adapt_main
    from psi4.driver.procrouting.isapol_native_factors import native_plain_df_operators
    auxiliary, main = recipe.build('MolecularAux'), adapt_main(wfn, caller_converged=True)
    coefficients = main.transform @ np.asarray(wfn.Ca())
    no = wfn.nalpha()
    ops = native_plain_df_operators(auxiliary, main.basis, coefficients, np.asarray(wfn.epsilon_a()).copy(),
                                    nocc=no, shell_count=len(recipe.shells), tile_columns=512)
    B = np.asarray(ops._ov).transpose(0, 2, 1).reshape(auxiliary.nfunction, -1)  # columns a*nocc+i
    return auxiliary, B, np.asarray(ops._gaps), np.asarray(core.IsaAuxCoulomb(auxiliary).metric()), \
        np.asarray(ops.plain_density_coefficients)


def _dense_zero_exchange(B, gaps, J, W, omega):
    b = np.linalg.solve(J, B)
    chi0 = (b*(-4*gaps/(gaps**2+omega**2))) @ b.T
    chi = np.linalg.solve(np.eye(len(J))-chi0 @ W, chi0)
    return .5*(chi+chi.T)


@pytest.mark.parametrize('small_water', ['water'], indirect=True)
def test_fdds_zero_exchange_kernel_factor_is_discriminated(small_water, tmp_path):
    """Well-conditioned spherical (rectangular T) declared AUX, x_alpha=0: native
    chi = sym((I - chi0 W)^-1 chi0) for W = 0 (uncoupled, tests the declared B) and W = J + cK."""
    wfn, _, args = small_water
    recipe = _recipe(wfn.molecule(), 'cc-pVDZ-RI', 'Spherical')
    auxiliary, B, gaps, J, density = _plain_operands(wfn, recipe)
    K = backend._kernel(auxiliary, density, args['response_grid'], args['smoothing'], args['shell_cutoff'],
                        backend._Ledger(_resources()))
    raw, transform = core.IsaAuxCoulomb(auxiliary).native_auxiliary()
    monomer = _monomer(wfn, raw, transform, tmp_path)
    assert monomer.model()['metric_lu_rcond'] > 1e-8 and monomer.model()['metric_dropped'] == 0
    for omega in args['quadrature'].frequencies:
        results = {}
        for c in (None, 0., .75, 1.):
            W = np.zeros_like(J) if c is None else J+c*K
            native = monomer.form_coefficient_response(omega, 0., core.Matrix.from_array(W))['response'].to_array()
            expected = _dense_zero_exchange(B, gaps, J, W, omega)
            np.testing.assert_allclose(native, expected, rtol=0, atol=1e-10*np.abs(expected).max())
            results[c] = native
        scale = np.abs(results[.75]).max()
        for c in (None, 0., 1.):
            assert np.abs(results[c]-results[.75]).max() > 1e-4*scale


@pytest.mark.parametrize('small_water', ['water'], indirect=True)
def test_fdds_zero_exchange_matches_reference_h2h1_with_plain_legs(small_water, tmp_path):
    """Same well-conditioned limit through the reference code: H1/H2 from _assemble at cx = 0
    with plain legs D = (J^-1 B)^T, solved by _H2H1Response, equals native chi for W = J + cK."""
    from psi4.driver.procrouting.isapol_basis import adapt_main
    from psi4.driver.procrouting.isapol_native_factors import native_plain_df_operators
    wfn, _, args = small_water
    recipe = _recipe(wfn.molecule(), 'cc-pVDZ-RI', 'Spherical')
    auxiliary, main = recipe.build('MolecularAux'), adapt_main(wfn, caller_converged=True)
    no = wfn.nalpha()
    ops = native_plain_df_operators(auxiliary, main.basis, main.transform @ np.asarray(wfn.Ca()),
                                    np.asarray(wfn.epsilon_a()).copy(), nocc=no, shell_count=len(recipe.shells),
                                    tile_columns=512)
    p, nv = auxiliary.nfunction, wfn.nmo()-no
    J = np.asarray(core.IsaAuxCoulomb(auxiliary).metric())
    K = backend._kernel(auxiliary, np.asarray(ops.plain_density_coefficients), args['response_grid'],
                        args['smoothing'], args['shell_cutoff'], backend._Ledger(_resources()))
    # Plain legs (no charge constraint), rows a*nocc+i like the reference OV fits.
    plain = np.column_stack(ops._dual_ov).reshape(p, no, nv).transpose(0, 2, 1).reshape(p, -1).T
    raw, transform = core.IsaAuxCoulomb(auxiliary).native_auxiliary()
    monomer = _monomer(wfn, raw, transform, tmp_path)
    for c in (0., .75):
        (tmp_path/f'reference{c}').mkdir()
        store = backend._Store(tmp_path/f'reference{c}', ledger())
        for name, value in (('gaps', ops._gaps), ('oo', ops._oo), ('ov', ops._ov), ('target', plain),
                            ('anchor', plain), ('kernel', K)):
            store.save(name, np.asarray(value))
        for kind in ('ov', 'vv'):
            for i, tile in enumerate(getattr(ops, '_dual_'+kind)):
                store.save(f'dual{kind}{i}', tile)
        backend._assemble(store, (p, no, nv), (len(ops._dual_ov), len(ops._dual_vv)), 0., c)
        reference = backend._H2H1Response(store, (p, no, nv), p)
        try:
            for omega in args['quadrature'].frequencies:
                expected, _, residual = reference.solve(omega)
                native = monomer.form_coefficient_response(omega, 0., core.Matrix.from_array(J+c*K))
                assert residual < 1e-12
                np.testing.assert_allclose(native['response'].to_array(), expected, rtol=0,
                                           atol=1e-10*np.abs(expected).max())
        finally:
            reference.close()


def test_fdds_one_transition_analytic_limit(tmp_path):
    """H2 (one occupied, one virtual), x_alpha=0: chi = L b b^T / (1 - L b^T W b), b = J^-1 B."""
    wfn = _pbe0('0 1\nH 0 0 0\nH 0 0 .74\nsymmetry c1\nno_com\nno_reorient', TOY)
    molecule = wfn.molecule()
    recipe = _recipe(molecule, 'cc-pVDZ-RI', 'Spherical')
    auxiliary, B, gaps, J, density = _plain_operands(wfn, recipe)
    assert B.shape[1] == 1
    raw, transform = core.IsaAuxCoulomb(auxiliary).native_auxiliary()
    monomer = _monomer(wfn, raw, transform, tmp_path)
    rng = np.random.default_rng(5)
    noise = rng.normal(size=J.shape)*1e-3
    W = J+.5*(noise+noise.T)
    b = np.linalg.solve(J, B[:, 0])
    for omega in (0., .7, 2.):
        L = -4*gaps[0]/(gaps[0]**2+omega**2)
        expected = L*np.outer(b, b)/(1-L*b @ W @ b)
        native = monomer.form_coefficient_response(omega, 0., core.Matrix.from_array(W))['response'].to_array()
        np.testing.assert_allclose(native, expected, rtol=0, atol=1e-10*np.abs(expected).max())


# ---------------------------------------------------------------- explicit native FDDS runner ----

def _exact_contraction(Q, chi):
    """-Q chi Q^T of the given float64 operands in exact integer arithmetic, rounded once."""
    def exact_integers(a):
        nonzero = a[a != 0]
        shift = max(0, 53-min(math.frexp(x)[1] for x in nonzero.tolist())) if nonzero.size else 0
        return np.array([int(Fraction(x)*(1 << shift)) for x in a.ravel().tolist()], dtype=object
                        ).reshape(a.shape), shift
    (q, sq), (c, sc) = exact_integers(np.asarray(Q, float)), exact_integers(np.asarray(chi, float))
    denominator = 1 << (2*sq+sc)
    return np.array([-n/denominator for n in q.dot(c).dot(q.T).ravel().tolist()]).reshape(len(Q), len(Q))


def _contraction_bound(Q, chi):
    """Componentwise a priori float64 bound gamma_(2p+1) |Q||chi||Q|^T for fl(fl(Q chi) Q^T), symmetrized."""
    n, u = 2*Q.shape[1]+1, 2.**-53
    return n*u/(1-n*u)*(np.abs(Q) @ np.abs(chi) @ np.abs(Q).T)


@pytest.mark.parametrize('small_water', ['water'], indirect=True)
def test_fdds_contraction_meets_forward_target_when_well_conditioned(small_water, tmp_path):
    """The runner's own contraction, fed entrywise-positive Q and chi (no cancellation, kappa = 1),
    meets the planned forward target |nonlocal - exact| <= 1e-13 max|exact|."""
    wfn, recipe, args = small_water
    omega = args['quadrature'].frequencies[0]
    with _runner(wfn, recipe, args, tmp_path, **_fdds()) as runner:
        runner.prepare()
        p, q = runner._moments.shape[1], runner._moments.shape[0]
        rng = np.random.default_rng(2026)
        Q = rng.uniform(.5, 1.5, (q, p))
        c = rng.uniform(.5, 1.5, (p, p))
        chi = .5*(c+c.T)

        class Positive:
            def form_coefficient_response(self, *a):
                return dict(response=core.Matrix.from_array(chi), native_dyson_ratio=1., s2_dyson_ratio=1.,
                            solve_residual=0., masked_transitions=0)

        native, moments = runner._fdds, runner._moments
        runner._fdds, runner._moments = Positive(), Q
        try:
            result = runner.solve(omega)
        finally:
            runner._fdds, runner._moments = native, moments
    exact = _exact_contraction(Q, chi)
    np.testing.assert_allclose(np.abs(Q) @ np.abs(chi) @ np.abs(Q).T, -exact, rtol=1e-14, atol=0)  # kappa = 1
    assert np.abs(result.nonlocal_response-exact).max() <= 1e-13*np.abs(exact).max()


def test_fdds_toy_nodes_are_admitted_with_owned_outputs(small_water, tmp_path, monkeypatch):
    """Toy declared recipes (not molecular acceptance): every registered node is admitted."""
    from psi4.driver.procrouting.isapol_distribution import analytic_df_moments
    wfn, recipe, args = small_water
    kernels = []
    original = backend._kernel
    def capture(*a, **k):
        kernels.append(original(*a, **k).copy())
        return kernels[-1].copy()
    monkeypatch.setattr(backend, '_kernel', capture)
    frequencies = args['quadrature'].frequencies
    with _runner(wfn, recipe, args, tmp_path, **_fdds()) as runner:
        runner.prepare()
        p = runner.dimensions[0]
        q = 25*len(args['sites'])
        native_files = list((next(tmp_path.iterdir())/'fdds').iterdir())
        # The sweep reservation is exactly caller allowances + Q + native memory + W.
        memory = runner.provenance['plan']['requirement']['memory_bytes']
        assert runner._held == dict(retained=runner._retained, moments=8*q*p, native=memory, W=8*p*p)
        assert runner.ledger.reserved == runner._retained+8*q*p+memory+8*p*p
        J = runner._fdds.metric().to_array()
        W = runner._fdds_kernel.to_array()
        solved = [runner.solve(omega) for omega in frequencies]
    assert native_files and _nothing_left(tmp_path)
    np.testing.assert_array_equal(W, .75*kernels[0]+J)
    assert np.abs(W-J-kernels[0]).max() > 1e-3*np.abs(W).max()
    guard = runner.provenance['metric_guard']
    assert guard['cutoff'] == backend.FDDS_METRIC_RCOND_CUTOFF == 1e-14
    assert guard['metric_lu_rcond'] == runner.provenance['native_model']['metric_lu_rcond'] > 5e-14
    assert runner.provenance['metric_minus_isa_aux_coulomb_max_abs'] < 1e-13
    assert runner.lw_residual_policy == 'reported_input_sum_rule' and 'rank-0' in runner.lw_disclosure
    Q = analytic_df_moments(recipe, runner.sites, 4).values
    arrays = []
    for omega, result in zip(frequencies, solved):
        diagnostics = dict(result.diagnostics)
        assert result.frequency == omega and result.model == runner.model
        assert diagnostics['native_dyson_ratio'] > 2e-13 and diagnostics['s2_dyson_ratio'] > 2e-13
        assert result.residual == diagnostics['solve_residual'] and np.isfinite(result.residual)
        assert diagnostics['metric_lu_rcond'] == guard['metric_lu_rcond']
        chi, nonlocal_response = result.target_response, result.nonlocal_response
        assert chi.shape == (p, p) and nonlocal_response.shape == (q, q)
        np.testing.assert_array_equal(chi, chi.T)
        np.testing.assert_array_equal(nonlocal_response, nonlocal_response.T)
        # Not the planned 1e-13*max|output| forward target: this contraction cancels (kappa ~ 3e4-5e4),
        # so it is checked against the exact value at the rigorous componentwise float64 bound.
        exact = _exact_contraction(Q, chi)
        np.testing.assert_array_less(np.abs(nonlocal_response-exact), _contraction_bound(Q, chi))
        arrays += [chi, nonlocal_response]
    assert all(a.base is None or a.base.flags.owndata for a in arrays)
    assert not any(np.shares_memory(a, b) for a, b in itertools.combinations(arrays, 2))

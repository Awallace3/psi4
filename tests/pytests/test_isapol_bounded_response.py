# Copyright (c) 2007-2026 The Psi4 Developers.
# SPDX-License-Identifier: LGPL-3.0-only
"""Bounded response runner: reference H2H1 primitives.

Small independent identities, not large reference fixtures. No PFIT, LW,
dispersion or ISA code is used; toy admissions are not molecular acceptance.
"""
import itertools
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


# ---------------------------------------------------------------- explicit native FDDS runner ----

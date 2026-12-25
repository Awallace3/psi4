# Copyright (c) 2007-2026 The Psi4 Developers.
# SPDX-License-Identifier: LGPL-3.0-only
"""Explicit bounded oeprop dispatch, preset policy, ATOMIC_* option activation and publication."""

import numpy as np
import pytest
import psi4
from psi4 import core
from psi4.driver.procrouting import isapol_bounded_oeprop as api
from psi4.driver.procrouting.isapol_logging import StageLog, _report_owned

TOY = 'O 0 0 0\nH .757 0 .586\nH -.757 0 .586'

CHANGED = {'ATOMIC_PROPERTY_AUXILIARY_BASIS': 'def2-universal-jkfit', 'ATOMIC_RESPONSE_RADIAL_POINTS': 30,
           'ATOMIC_RESPONSE_SPHERICAL_POINTS': 86, 'ATOMIC_REFINEMENT_POINTS': 48, 'ATOMIC_REFINEMENT_SEED': 5,
           'ATOMIC_REFINEMENT_LOWER_LIMIT': 1.5, 'ATOMIC_REFINEMENT_UPPER_LIMIT': 3.5,
           'ATOMIC_REFINEMENT_WEIGHT_TYPE': 5, 'ATOMIC_REFINEMENT_WEIGHT_COEFFICIENT': 2e-4,
           'ATOMIC_REFINEMENT_CUTOFF': 1e-3, 'ATOMIC_LOCALIZATION_RANK_LIMIT': 1,
           'ATOMIC_REFINEMENT_RANK_LIMIT': 1, 'ATOMIC_REFINEMENT_HYDROGEN_RANK_LIMIT': 3,
           'ATOMIC_OV_CHARGE_PENALTY': 10., 'ATOMIC_OV_METRIC_DAMPING': .01,
           'ATOMIC_SCF_ASYMPTOTIC_CORRECTION': 'FIXED_GRAC', 'ATOMIC_SCF_EXPECTED_GRAC_SHIFT': .1,
           'ATOMIC_PROPERTY_PRINT': 2}


@pytest.fixture
def water():
    core.clean_options()
    return core.Wavefunction.build(psi4.geometry(
        '0 1\nO 0 0 0\nH -.75 0 -.58\nH .75 0 -.58\nsymmetry c1\nno_com\nno_reorient'), 'sto-3g')


def _owned(wfn):
    return {k for k in list(wfn.scalar_variables())+list(wfn.array_variables())
            if _report_owned(k, *api.REFINED_DISPERSION_NAMESPACE)}


@pytest.mark.parametrize('preset', ['water', 'benzene'])
def test_presets_share_camcasp_defaults(preset):
    core.clean_options()
    v = api.settings(preset, {})
    assert (v['radial_points'], v['spherical_points'], v['npoints']) == (100, 200, 2000)
    s = v['smoothing']
    assert (s.rho_epsilon, s.f_max, s.fd_delta, s.fd_alpha, v['shell_cutoff']) == (1e-8, 1000., .01, 1., 1e-8)
    assert (v['weight_type'], v['weight_coefficient'], v['cutoff']) == (3, 1e-3, 1e-4)
    assert (v['rank_limit'], v['hydrogen_rank_limit']) == (2, 2)  # localize.py hlimit=limit
    assert v['declared_variables'] is None  # cutoff-derived, as CamCASP process writes it
    assert v['auxiliary_basis'] == 'aug-cc-pVTZ-RI'
    assert v['anchor_metric_damping'] == .0005
    assert v['scf_correction'] == 'AUTO'
    assert (v['distribution'], v['response'], v['fdds']) == ('df_centre_analytic', 'reference_h2h1', None)


def test_registered_defaults_are_the_preset_and_each_option_activates():
    core.clean_options()
    assert set(CHANGED) == set(api.OPTION_MAP.values())
    key_of = {option: key for key, option in api.OPTION_MAP.items()}
    preset = api.settings('water', {})
    for option in CHANGED:
        if option != 'ATOMIC_SCF_EXPECTED_GRAC_SHIFT':  # 0.0 stands for undeclared
            assert str(core.get_global_option(option)).upper() == str(preset[key_of[option]]).upper(), option
    for option, value in CHANGED.items():
        core.clean_options()
        core.set_global_option(option, value)
        v = api.settings('water', {})
        assert v[key_of[option]] == core.get_global_option(option)
        assert core.get_global_option(option) in (value, value.upper() if isinstance(value, str) else value)
        assert all(v[k] == preset[k] for k in api.OPTION_MAP if k != key_of[option])
    core.clean_options()


def test_auto_correction_follows_the_scf_functional(water):
    assert api.resolve_correction(water, 'AUTO', None) == ('NONE', None)
    assert api.resolve_correction(water, 'AUTO', .13) == ('FIXED_GRAC', .13)
    assert api.resolve_correction(water, 'NONE', None) == ('NONE', None)


def test_water_axes_and_parameter_model(water):
    sites, bonds = api.preset_sites(water.molecule(), 'water')
    assert bonds == [(1, 0), (2, 0)]
    assert [s.rank_limit for s in sites] == [2, 2, 2]
    assert [s.site_type for s in sites] == ['O', 'H', 'H']  # H2 is a COPY of H1
    sites, _ = api.preset_sites(water.molecule(), 'water', 2, 1)
    assert [s.rank_limit for s in sites] == [2, 1, 1]
    for s in sites:
        frame = np.asarray(s.frame)
        np.testing.assert_allclose(frame.T @ frame, np.eye(3), atol=1e-15)


def test_preset_axes_rotate_with_the_molecule(water):
    rotation = np.linalg.qr(np.random.default_rng(3).normal(size=(3, 3)))[0]
    rotation *= np.linalg.det(rotation)
    rotated = water.molecule().clone()
    rotated.set_geometry(core.Matrix.from_array(water.molecule().geometry().np @ rotation.T))
    for s, r in zip(*(api.preset_sites(m, 'water')[0] for m in (water.molecule(), rotated))):
        np.testing.assert_allclose(np.asarray(r.frame), rotation @ np.asarray(s.frame), atol=1e-12)


def test_public_dispatch_owned_result_and_unchanged_return(water, monkeypatch):
    sentinel, captured = object(), {}

    def backend(wfn, recipe, **kwargs):
        captured.update(kwargs)
        assert wfn is water and recipe.representation == 'Cartesian'
        return sentinel

    monkeypatch.setattr(api, 'bounded_properties', backend)
    assert psi4.oeprop(water, 'ATOMIC_REFINED_POLARIZABILITIES', atomic_backend='BOUNDED_DF',
        preset='water', npoints=32, radial_points=20, spherical_points=50, log=StageLog(0)) is None
    assert psi4.atomic_property_result(water) is sentinel
    assert captured['lattice_options'].npoints == 32
    assert (captured['distribution'], captured['distributed_moments']) == ('df_centre_analytic', None)
    assert (captured['response'], captured['fdds']) == ('reference_h2h1', None)
    assert captured['declared_variables'] is None
    assert captured['scf_correction'] == 'NONE' and captured['expected_grac_shift'] is None
    assert captured['weight_type'] == 3
    assert captured['resources'].max_bytes == core.get_memory()
    assert captured['publish_qcvariables'] is False  # only the dispersion task publishes
    psi4.oeprop(water, 'ATOMIC_REFINED_DISPERSION', atomic_backend='BOUNDED_DF', preset='water',
                npoints=32, radial_points=20, spherical_points=50, log=StageLog(0))
    assert captured['publish_qcvariables'] is True


@pytest.fixture(scope='module')
def sealed_water():
    core.be_quiet()
    core.clean_options()
    molecule = psi4.geometry('0 1\n'+TOY+'\nsymmetry c1\nno_com\nno_reorient')
    psi4.set_options({'basis': 'sto-3g', 'reference': 'rks', 'scf_type': 'pk',
                      'e_convergence': 1e-10, 'd_convergence': 1e-10,
                      'dft_radial_points': 50, 'dft_spherical_points': 110})
    _, wfn = psi4.energy('pbe0', molecule=molecule, return_wfn=True)
    core.clean_options()
    return wfn


def test_live_oeprop_publishes_latest_result(sealed_water, tmp_path):
    from psi4.driver.procrouting.isapol_native import Quadrature
    wfn = sealed_water
    small = dict(atomic_backend='BOUNDED_DF', preset='water', npoints=32, radial_points=20, spherical_points=50,
                 rank_limit=1, hydrogen_rank_limit=1, localization_rank_limit=1, weight_type=4,
                 weight_coefficient=1e-5, max_order=8, quadrature=Quadrature.from_casimir(core.CasimirGrid(2, .5)),
                 scratch_directory=tmp_path, log=StageLog(0))
    wfn.set_variable('UNRELATED SENTINEL', 5.)
    # without scratch_directory: Psi4's own scratch
    assert psi4.oeprop(wfn, 'ATOMIC_REFINED_POLARIZABILITIES', **{**small, 'scratch_directory': None}) is None
    polarizabilities = psi4.atomic_property_result(wfn)
    assert len(polarizabilities.refinements) == 3 and not _owned(wfn)
    psi4.oeprop(wfn, 'ATOMIC_REFINED_DISPERSION', 'ATOMIC_REFINED_POLARIZABILITIES', **small)
    result = psi4.atomic_property_result(wfn)
    assert result is not polarizabilities
    for a, b in zip(result.refined_tensors[1], polarizabilities.refined_tensors[1]):
        np.testing.assert_array_equal(a, b)
    published = _owned(wfn)
    # Rank-1 sites: C6 is complete, C8 needs rank 2 and is published as INCOMPLETE.
    pairs = {(p.label_a, p.label_b): p for p in result.dispersion.pairs}
    c6, c8 = pairs['O', 'H1'].coefficients
    assert c6.unrestricted_complete and not c8.unrestricted_complete
    assert wfn.variable('ATOMIC REFINED DISPERSION C6 O H1') == c6.value
    assert wfn.variable('ATOMIC REFINED DISPERSION C8 O H1 INCOMPLETE') == c8.value
    assert 'ATOMIC REFINED DISPERSION C8 O H1' not in published
    assert 'ATOMIC REFINED DISPERSION C6 TOTAL' in published
    assert 'ATOMIC REFINED DISPERSION C8 TOTAL INCOMPLETE' in published
    assert wfn.variable('ATOMIC REFINED DISPERSION MAX ORDER') == 8.
    assert not list(tmp_path.iterdir())
    assert wfn.variable('UNRELATED SENTINEL') == 5.

"""Native request/transport seams only; no campaign SCF is run here."""
import json
import io

import numpy as np
import pytest

from psi4.driver.procrouting.isapol_molecular import MolecularDeclaration, PROFILE
from psi4.driver.procrouting.isapol_schema import NativeMonomerRequest


def request_data():
    declaration = MolecularDeclaration(PROFILE, (np.eye(3),)*3, ((0, 1), (0, 2)))
    return dict(
        schema='native-monomer-request/2', point_group='c1', declaration=declaration.as_dict(),
        resources=dict(max_bytes=1024**3, max_work=100_000_000_000_000,
                       max_io_bytes=64*1024**3, capacity='large'),
        max_replay_work=1_000_000_000_000,
        implementation_sha256=dict(core='0'*64, isapol_python='1'*64))


def test_native_request_is_strict_json_and_retains_finite_model_inputs():
    raw = request_data()
    request = NativeMonomerRequest.from_dict(json.loads(json.dumps(raw)))
    assert request.as_dict() == raw
    assert request.declaration.profile == PROFILE
    assert request.resources.capacity == 'large'


def input_molecule():
    import psi4
    return psi4.geometry(
        '0 1\nO 0 0 0\nH 1.4 0 1\nH -1.4 0 1\n'
        'symmetry c1\nno_com\nno_reorient\nunits bohr')


def test_numeric_tensor_artifact_roundtrips_through_json_without_pickle():
    from psi4.driver.procrouting import isapol_schema as api
    local = np.arange(11*3*15*15, dtype=np.float64).reshape(11, 3, 15, 15)
    refined = np.arange(11*3*9*9, dtype=np.float64).reshape(11, 3, 9, 9) / 10
    buffer = io.BytesIO()
    np.savez(buffer, local=local, refined=refined)
    artifact = api.tensor_artifact(buffer.getvalue())
    saved = json.loads(json.dumps(artifact, allow_nan=False))
    decoded = api.decode_tensor_artifact(saved)
    np.testing.assert_array_equal(decoded['local'], local)
    np.testing.assert_array_equal(decoded['refined'], refined)
    assert artifact['encoding'] == 'base64'
    assert artifact['size'] == len(buffer.getvalue())


def schema_spec():
    return dict(
        driver='properties', model=dict(method='pbe0', basis='aug-cc-pvtz'),
        keywords=dict(
            reference='rhf', puream=True, scf_type='pk', guess='sad',
            e_convergence=1e-12, d_convergence=1e-12,
            function_kwargs=dict(native_monomer=request_data())),
        extras={})


def molecule_schema():
    return dict(symbols=['O', 'H', 'H'], geometry=[0., 0., 0., 1.4, 0., 1., -1.4, 0., 1.],
                molecular_charge=0., molecular_multiplicity=1,
                fix_com=True, fix_orientation=True, fix_symmetry='c1')


def test_schema_admission_binds_geometry_without_mutating_inputs():
    from psi4.driver.procrouting import isapol_schema as api
    spec, molecule = schema_spec(), molecule_schema()
    before = json.dumps([spec, molecule], sort_keys=True)
    request, snapshot = api.admit_native_schema(spec, molecule)
    assert request.as_dict() == request_data()
    api.check_native_geometry(input_molecule(), snapshot)
    moved = input_molecule()
    from psi4 import core
    moved.set_geometry(core.Matrix.from_array(moved.geometry().np + [1., 0., 0.]))
    assert json.dumps([spec, molecule], sort_keys=True) == before


@pytest.mark.parametrize('version', [1, 2])
@pytest.mark.parametrize('cached_symmetry', [None, 'c2v', 'c1'])
def test_synthetic_qcschema_route_preserves_extras_and_standard_dipole(
        monkeypatch, tmp_path, version, cached_symmetry):
    """Stub the quantum boundary; this is NOT a molecular acceptance run."""
    from psi4 import core, schema_wrapper
    from psi4.driver.procrouting import isapol_schema as api
    pins = request_data()['implementation_sha256']
    monkeypatch.setattr(api, 'implementation_identity', lambda: dict(sha256=pins))
    monkeypatch.setattr(core, 'get_memory', lambda: 2*1024**3)
    seen = []
    def descriptor_driver(method, **kwargs):
        assert method == 'pbe0'
        assert 'native_monomer' not in kwargs
        assert kwargs['properties'] == ['dipole'] and kwargs['return_wfn']
        wfn = core.Wavefunction.build(kwargs['molecule'], 'sto-3g')
        dipole = core.Matrix.from_array(np.array([[.1, .2, .3]]))
        core.set_variable('PBE0 DIPOLE', dipole)
        wfn.set_variable('PBE0 DIPOLE', dipole)
        seen.append(wfn)
        return 0., wfn
    payload = dict(schema='native-monomer-artifacts/2',
                   qualification='SYNTHETIC TRANSPORT FIXTURE, NOT MOLECULAR DATA')
    def synthetic_native(wfn, request):
        assert wfn is seen[-1] and request.as_dict() == request_data()
        return payload
    monkeypatch.setitem(schema_wrapper.methods_dict_, 'properties', descriptor_driver)
    monkeypatch.setattr(api, 'execute_native_request', synthetic_native)
    specification = schema_spec()
    molecule = dict(molecule_schema(), fix_symmetry=cached_symmetry, schema_name='qcschema_molecule',
                    schema_version=2 if version == 1 else 3)
    if version == 1:
        data = dict(schema_name='qcschema_input', schema_version=1, molecule=molecule,
                    **specification)
    else:
        data = dict(schema_name='qcschema_atomic_input', schema_version=2,
                    molecule=molecule, specification=specification)
    manager = core.IOManager.shared_object()
    previous_scratch = manager.get_default_path()
    manager.set_default_path(str(tmp_path))
    try:
        output = schema_wrapper.run_qcschema(data, return_dict=True)
    finally:
        manager.set_default_path(previous_scratch)
    assert output['success'], output.get('error')
    assert output['extras']['psi4:native_monomer'] == payload
    construction = output['extras']['psi4:native_monomer']['molecule_construction']
    assert construction['input_fix_symmetry'] == cached_symmetry
    assert construction['requested_point_group'] == construction['effective_point_group'] == 'c1'
    assert construction['max_abs_coordinate_change_bohr'] == 0.
    np.testing.assert_array_equal(np.asarray(output['return_result']['dipole']).ravel(), [.1, .2, .3])
    stored_input = output['input_data'] if version == 2 else output
    if version == 2:
        stored_input = stored_input['specification']
    assert stored_input['keywords']['function_kwargs']['native_monomer'] == request_data()


@pytest.mark.long
def test_hydrogen_bromide_c6_matches_experiment():
    """C6 from dipole oscillator strength distributions: Kumar and Meath, Mol. Phys. 54, 823 (1985).

    CamCASP gives no reference for S, Cl and Br."""
    import psi4
    from psi4.driver.procrouting.isapol_schema import implementation_identity
    identity = [[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]]
    request = dict(
        schema='native-monomer-request/3', point_group='c1',
        declaration=dict(schema='native-monomer-declaration/1', profile='s66-chno-isa-a-v2',
                         frames=[identity, identity], bonds=[[0, 1]]),
        resources=dict(capacity='large', max_bytes=4*2**30, max_work=6*10**12, max_io_bytes=16*2**30),
        max_replay_work=10**12, pfit_maximum_work_bytes=2**28,
        implementation_sha256=dict(implementation_identity()['sha256']))
    psi4.set_memory('5 GiB')
    result = psi4.schema_wrapper.run_qcschema(dict(
        schema_name='qcschema_input', schema_version=1, driver='properties',
        model=dict(method='pbe0', basis='aug-cc-pvtz'),
        molecule=dict(symbols=['Br', 'H'], geometry=[0., 0., 0., 0., 0., 2.67],
                      fix_com=True, fix_orientation=True),
        keywords=dict(reference='rhf', scf_type='df', guess='sad', puream=True, e_convergence=1e-10,
                      d_convergence=1e-10, function_kwargs=dict(properties=['dipole'], native_monomer=request))),
        return_dict=True)
    assert result['success'], result.get('error')
    variables = result['extras']['qcvars']
    assert variables['ATOMIC REFINED DISPERSION C6 TOTAL'] == pytest.approx(216.6, rel=.02)

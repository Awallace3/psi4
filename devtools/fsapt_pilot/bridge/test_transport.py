"""Offline QCEngine v1 contract test; no server or real Psi4 calls."""
import json
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import qcengine
import qcelemental as qcel
import pytest
import fsapt_worker as worker
import water
from df_workspace import cached_plan


def test_preflight_uses_scf_screening_only():
    queries = []
    def query(a, b, direct, threshold):
        queries.append((a, b, direct, threshold))
        return {"persistent_device_bytes": 123}
    options = {("SCF", "SCREENING"): "CSAM", ("SCF", "INTS_TOLERANCE"): 1e-12,
               ("FISAPT", "INTS_TOLERANCE"): 0.0}
    core = SimpleNamespace(get_option=lambda m, k: options[m, k], cuest_estimate_df_plan_memory=query)
    result = cached_plan(core, "primary", "jkfit")
    assert result["scf_pq_threshold"] == 1e-12 and result["persistent_device_bytes"] == 123
    options["SCF", "SCREENING"] = "NONE"
    with pytest.raises(ValueError):
        cached_plan(core, "primary", "jkfit")
    assert queries == [("primary", "jkfit", False, 1e-12)]


def test_transport(tmp_path, monkeypatch):
    for key in ("DRIVER_PIN","BINARY_PIN","FSAPT_GATE","TRANSPORT_PIN"):
        monkeypatch.setenv(key,"offline")
    qcengine.register_program(worker.CachedFSAPT())
    atoms = [line.split() for line in water.GEOM.splitlines() if len(line.split())==4]
    mol = qcel.models.Molecule(symbols=[a[0] for a in atoms],geometry=[[float(x)/qcel.constants.bohr2angstroms
        for x in a[1:]] for a in atoms],fragments=[[0,1,2],[3,4,5]],fragment_charges=[0,0],
        fragment_multiplicities=[1,1],fix_com=True,fix_orientation=True,fix_symmetry="c1")
    inp = qcel.models.AtomicInput(molecule=mol,driver="energy",model={"method":water.METHOD,"basis":water.BASIS},
        keywords={**water.settings("hf"),**water.per_entry("forward")},protocols={"native_files":"all"})
    with pytest.raises(worker.InputError):
        worker.unpack(inp.copy(update={"keywords":dict(inp.keywords,cuest_df_integral_direct=True)}),tmp_path/"bad")
    with monkeypatch.context() as ctx:
        ctx.setenv("FSAPT_GATE",worker.CLUSTER_TAG)
        kw = dict(water.settings("pbe0"),groups=water.GROUPS,basis_assignment=water.ASSIGNMENT)
        assert worker.unpack(inp.copy(update={"keywords":kw}),tmp_path/"iso")=="pbe0"
        assert not (tmp_path/"iso/field.json").exists()
        for extra in (inp.keywords, dict(kw, function_kwargs=inp.keywords["function_kwargs"]),
                      dict(kw, cuest_df_integral_direct=True), dict(kw,sapt_dft_functional="hf"),
                      dict(kw, sapt_dft_grac_compute="none")):
            with pytest.raises(worker.InputError):
                worker.unpack(inp.copy(update={"keywords":extra}),tmp_path/"unexpected")
    with monkeypatch.context() as ctx:
        ctx.setenv("FSAPT_GATE","amw_j8_pool_d2b_v1")
        for name in ("a-new-target_0333", "tyk2_0014", "thrombin_0000"):
            kw = dict(inp.keywords,basis_assignment=dict(water.ASSIGNMENT,name=name))
            assert worker.unpack(inp.copy(update={"keywords":kw}),tmp_path/name)=="hf"

    def dummy_driver(argv,**kwargs):
        src, out = map(Path,argv[3:5])
        assert json.loads((src/"field.json").read_text())==water.FIELDS["forward"]
        assert json.loads((src/"basis.json").read_text())==water.ASSIGNMENT
        out.mkdir()
        (out/"result.json").write_text(json.dumps(dict(method="hf",options={"cuest_df_integral_direct":False},
            hartree=-.01,nbf=65,components={"IND":-.001},versions={"psi4":"1.10"})))
        (out/"groups.json").write_text("{}")
        (out/"fragments.npz").write_bytes(b"abc")
        (out/"psi4.out").write_text("mock")
        return SimpleNamespace(returncode=0)

    monkeypatch.setenv("FSAPT_LOG_DIR",str(tmp_path))
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES","0")
    with patch.object(worker,"subprocess",SimpleNamespace(run=dummy_driver)):
        for attempt in range(2):
            result = qcengine.compute(inp,water.PROGRAM,task_config={"memory":60,"ncores":1,
                "scratch_directory":str(tmp_path)},raise_error=True)
    assert len(list(tmp_path.glob("attempt-*/calculation/result.json"))) == 2
    response = result.dict(encoding="json")
    assert response["native_files"]["fragments.npz.b64"]=="YWJj"
    assert response["extras"]["fsapt"]["nbf"]==65
    assert response["extras"]["fsapt"]["transport_pin"]=="offline"
    assert response["extras"]["qcvars"]=={"SAPT IND ENERGY":-.001}
    assert response["stdout"]=="mock"
    assert response["return_result"]==-.01
    calls = []
    def failed_driver(argv, **kwargs):
        calls.append(argv)
        return SimpleNamespace(returncode=1, stderr="workspace rejected")
    with patch.object(worker,"subprocess",SimpleNamespace(run=failed_driver)):
        for _ in range(2):
            with pytest.raises(worker.InputError, match="workspace rejected"):
                qcengine.compute(inp,water.PROGRAM,task_config={"memory":60,"ncores":1,
                    "scratch_directory":str(tmp_path)},raise_error=True)
    assert len(calls)==1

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

    with patch.object(worker,"subprocess",SimpleNamespace(run=dummy_driver)):
        result = qcengine.compute(inp,water.PROGRAM,task_config={"memory":12,"ncores":1,
            "scratch_directory":str(tmp_path)},raise_error=True)
    response = result.dict(encoding="json")
    assert response["native_files"]["fragments.npz.b64"]=="YWJj"
    assert response["extras"]["fsapt"]["nbf"]==65
    assert response["extras"]["fsapt"]["transport_pin"]=="offline"
    assert response["extras"]["qcvars"]=={"SAPT IND ENERGY":-.001}
    assert response["stdout"]=="mock"
    assert response["return_result"]==-.01

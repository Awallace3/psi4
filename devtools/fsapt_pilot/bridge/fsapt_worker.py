"""QCSchema v1/v2 adapter for the pinned Psi4 F-SAPT driver, not a global Psi4 override."""
import base64
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
import qcelemental as qcel
from qcengine.exceptions import InputError
from qcengine.programs.model import ProgramHarness

from water import PROGRAM, METHOD, BASIS, settings

DRIVER = Path(__file__).resolve().parents[1] / "run.py"
CLUSTER_TAG = "amw_j8_qm_cluster_pbe0_d2b_v1"


def unpack(inp, src):
    """Reconstruct solely from the server-supplied task, never the reference files."""
    kw = dict(inp.keywords)
    isolated = os.environ.get("FSAPT_GATE") == CLUSTER_TAG
    field = None if isolated else kw.pop("function_kwargs")["external_potentials"]
    groups, basis = kw.pop("groups"), kw.pop("basis_assignment")
    fn = kw["sapt_dft_functional"]
    # QCFractal dispatches by tag and program. Names and preparation labels
    # are metadata, not routing constraints for this QCEngine program.
    # Keep the archived specification unchanged. Only the entry-level B
    # potential is omitted. A separate compute tag selects the isolated path.
    expected = settings("pbe0" if isolated else fn)
    if not (fn in ("hf","pbe0") and kw == expected and inp.model.method == METHOD
            and inp.model.basis == BASIS and inp.driver.value == "energy"):
        raise InputError("The task does not match the pinned cached DF specification")
    mol = inp.molecule
    assert mol.fix_com and mol.fix_orientation and len(mol.fragments) == 2
    if not isolated:
        assert list(field)==["B"] and np.isfinite(field["B"]).all()
    assert np.array_equal(np.concatenate(mol.fragments), np.arange(len(mol.symbols)))
    lines = []
    for k, frag in enumerate(mol.fragments):
        if k:
            lines.append("--")
        assert mol.fragment_multiplicities[k] == 1
        lines.append(f"{int(mol.fragment_charges[k])} 1")
        assert sorted(i for g in groups["AB"[k]].values() for i in g)==[int(i)+1 for i in frag]
        for i in frag:
            xyz = mol.geometry[i]*qcel.constants.bohr2angstroms
            lines.append(str(mol.symbols[i])+" "+" ".join(f"{x:.12f}" for x in xyz))
    src.mkdir()
    (src/"dimer.geometry").write_text("\n".join(lines+["units angstrom","symmetry c1","no_reorient","no_com",""]))
    for name, obj in [("groups",groups), ("basis",basis)]:
        (src/f"{name}.json").write_text(json.dumps(obj,allow_nan=False))
    if not isolated:
        (src/"field.json").write_text(json.dumps(field,allow_nan=False))
    return fn


class CachedFSAPT(ProgramHarness):
    _defaults = dict(name=PROGRAM, scratch=True, thread_safe=False, thread_parallel=True,
                     node_parallel=False, managed_memory=True)

    @staticmethod
    def found(raise_error=False):
        return bool(os.environ.get("FSAPT_GATE")) and DRIVER.is_file()

    def get_version(self):
        return "1.0"

    def compute(self, input_data, config):
        if not __debug__ or config.memory < 8:
            raise InputError("Need assertions and >=8 GiB")
        # QCFractal 0.63 submits v1, but QCEngine >=0.50 always passes v2
        # to the harness and converts the returned model back for the caller.
        original = input_data
        if original.schema_version == 2:
            input_data = original.convert_v(1)
        with tempfile.TemporaryDirectory(dir=config.scratch_directory) as d:
            work = Path(d)
            src, out = work/"inputs", work/"result"
            try:
                fn = unpack(input_data, src)
            except (AssertionError, KeyError, ValueError, AttributeError) as exc:
                raise InputError(f"Unsupported F-SAPT task: {exc}") from exc
            env = dict(os.environ, TMPDIR=d, SCRATCH=d, PSI_SCRATCH=d, OMP_NUM_THREADS=str(config.ncores))
            if os.environ.get("FSAPT_LOG_DIR"):
                if config.memory < 52 or not env.get("CUDA_VISIBLE_DEVICES") or "," in env["CUDA_VISIBLE_DEVICES"]:
                    raise InputError("Expected a dedicated GPU and 55 GB of host workspace")
                # The server auto-resets even input_error. Do not pay for
                # another failed Psi4 call for this exact input on this GPU.
                fingerprint = hashlib.sha256(fn.encode())
                for item in sorted(src.iterdir()):
                    fingerprint.update(hashlib.sha256(item.read_bytes()).digest())
                failure = Path(os.environ["FSAPT_LOG_DIR"]) / (fingerprint.hexdigest() + ".failed")
                if failure.exists():
                    raise InputError("Prior failure in this allocation; not rerunning: " + failure.read_text())
                # QCFractal may send the same input back to this manager after
                # failure. Preserve every attempt, including partial diagnostics.
                parent = tempfile.mkdtemp(prefix="attempt-", dir=os.environ["FSAPT_LOG_DIR"])
                out = Path(parent) / "calculation"
            isolated = env["FSAPT_GATE"] == CLUSTER_TAG
            case = "cluster" if isolated else "mixed"
            run = subprocess.run([sys.executable,"-P",str(DRIVER),str(src),str(out),case,fn],
                                 cwd=d, env=env, capture_output=True, text=True)
            if run.returncode:
                log = (out/"psi4.out").read_text()[-1600:] if (out/"psi4.out").exists() else ""
                message = f"Cached DF validation failed: {run.stderr[-2000:]} {log}"
                if os.environ.get("FSAPT_LOG_DIR"):
                    failure.write_text(message)
                raise InputError(message)
            meta = json.loads((out/"result.json").read_text())
            meta["transport_pin"] = os.environ["TRANSPORT_PIN"]
            meta["worker_schema_version"] = original.schema_version
            meta["groups_kcal_mol"] = json.loads((out/"groups.json").read_text())
            if isolated:
                assert meta["environment"] == "iso" and meta["case"] == "cluster"
                assert "field.json" not in meta["inputs"]
                for key in ("Frag1","Frag2"):
                    assert not any(label.startswith("Extern-") for label in meta["groups_kcal_mol"][key])
            raw = (out/"fragments.npz").read_bytes()
            meta["sha256"] = hashlib.sha256(raw).hexdigest()
            meta["units"] = {"components":"hartree","pair_matrices":"hartree","QA_QB":"population",
                             "groups":"kcal/mol","external_positions":"bohr"}
            assert meta["method"]==fn and not meta["options"]["cuest_df_integral_direct"]
            payload = input_data.dict()
            payload.update(schema_name="qcschema_output", success=True, return_result=meta["hartree"],
                           properties=dict(return_energy=meta["hartree"],calcinfo_nbasis=meta["nbf"]),
                           extras={"fsapt":meta,"qcvars":{f"SAPT {k} ENERGY":v for k,v in meta["components"].items()}},
                           native_files={"fragments.npz.b64":base64.b64encode(raw).decode("ascii")},
                           stdout=(out/"psi4.out").read_text(),
                           provenance=dict(creator="Psi4", version=meta["versions"]["psi4"], routine=PROGRAM))
            result = qcel.models.AtomicResult(**payload)
            if original.schema_version == 2:
                return result.convert_v(2, external_input_data=original)
            return result

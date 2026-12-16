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


def unpack(inp, src):
    """Reconstruct solely from the server-supplied task, never the reference files."""
    kw = dict(inp.keywords)
    field = kw.pop("function_kwargs")["external_potentials"]
    groups, basis = kw.pop("groups"), kw.pop("basis_assignment")
    fn = kw["sapt_dft_functional"]
    if os.environ["FSAPT_GATE"] == "amw_j8_pool_d2b_v1":
        if basis["name"] not in ("thrombin_0008","tyk2_0010","cdk2_0010","ptp1b_0018"):
            raise InputError("Outside the approved four-entry pilot")
    elif os.environ["FSAPT_GATE"].startswith("amw_j8_"):
        if os.environ["FSAPT_GATE"] != f'amw_j8_{basis["name"].split("_")[0]}_{fn}_v1':
            raise InputError("Wrong target or method for this worker")
    if not (fn in ("hf","pbe0") and kw == settings(fn) and inp.model.method == METHOD
            and inp.model.basis == BASIS and inp.driver.value == "energy"):
        raise InputError("The task does not match the pinned cached DF specification")
    mol = inp.molecule
    assert mol.fix_com and mol.fix_orientation and len(mol.fragments) == 2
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
    for name, obj in [("groups",groups), ("basis",basis), ("field",field)]:
        (src/f"{name}.json").write_text(json.dumps(obj,allow_nan=False))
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
            if env["FSAPT_GATE"] == "amw_j8_pool_d2b_v1" and not env.get("FSAPT_LOG_DIR"):
                raise InputError("Missing GPU worker initialization")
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
            run = subprocess.run([sys.executable,"-P",str(DRIVER),str(src),str(out),"mixed",fn],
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

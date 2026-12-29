"""Exercise QCFractal's tempfile handling without submitting or computing."""

import json
import os
from pathlib import Path
import subprocess
import tempfile
from types import SimpleNamespace
from unittest.mock import patch

import pytest


SCRIPT = Path(__file__).with_name("pool_scratch.sh")


def test_worker_scratch(tmp_path, monkeypatch):
    from qcfractalcompute.apps.qcengine import qcengine_conda_app
    from qcportal.compression import compress, CompressionEnum

    local = tmp_path / "node"
    local.mkdir()
    monkeypatch.setenv("SLURM_TMPDIR", str(local))
    monkeypatch.setenv("SLURM_JOB_ID", "1234")
    base = tmp_path / "shared"
    worker = subprocess.check_output(
        [
            "bash",
            "-ec",
            'source "$1"; j8_scratch "$2"; printenv TMPDIR TEMP TMP PSI_SCRATCH SCRATCH',
            "test",
            SCRIPT,
            base,
        ],
        text=True,
    )
    assert len(set(worker.splitlines())) == 1
    scratch = Path(worker.splitlines()[0])
    for key in ("TMPDIR", "TEMP", "TMP", "PSI_SCRATCH", "SCRATCH"):
        monkeypatch.setenv(key, str(scratch))
    assert scratch.parent == base and scratch.stat().st_mode & 0o777 == 0o700
    config = SimpleNamespace(
        scratch_directory="$TMPDIR",
        memory_per_worker=96,
        qcengine_memory_per_worker=None,
        cores_per_worker=8,
    )
    payload = compress({}, CompressionEnum.zstd)[0]

    def check_input(_env, cmd, cwd, _extra):
        path = Path(cmd[-1])
        assert path.parent == Path(os.path.expandvars(cwd)) == scratch
        assert json.loads(path.read_text())["task_config"]["scratch_directory"] == str(
            scratch
        )
        return True

    monkeypatch.setattr(tempfile, "tempdir", None)
    with patch("qcfractalcompute.apps.helpers.run_conda_subprocess", check_input):
        assert qcengine_conda_app(1, payload, config, None)
        local.rename(tmp_path / "removed")
        assert qcengine_conda_app(2, payload, config, None)
        scratch.rename(tmp_path / "lost")
        with pytest.raises(FileNotFoundError):
            qcengine_conda_app(3, payload, config, None)


def test_lost_scratch_stops_own_batch_shell(tmp_path):
    script = """
        source "$1"
        SLURM_JOB_ID=1234
        j8_scratch "$2"
        rmdir -- "$TMPDIR"
        trap 'exit 74' USR1
        owner=$BASHPID
        j8_watch "$owner" &
        wait $!
    """
    run = subprocess.run(
        ["bash", "-ec", script, "test", SCRIPT, tmp_path / "shared"],
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert run.returncode == 74 and "scratch unavailable" in run.stderr

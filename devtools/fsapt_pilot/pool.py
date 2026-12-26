"""Configure and preflight a wave-three-only QCFractal manager with elastic workers."""
import os
from pathlib import Path
import shlex
import subprocess
import sys
from unittest.mock import patch

import yaml
from qcfractalcompute.apps.app_manager import discover_programs_conda
from qcfractalcompute.config import read_configuration
from qcfractalcompute.executors import build_executor


def configure(root):
    assert __debug__ and os.environ["FSAPT_GATE"] == "amw_j8_wave3_inferno_d2b_v1"
    driver = Path(__file__).resolve().parent
    tree = driver.parents[1]
    cmd = shlex.join(["source", str(driver/"pool_env.sh"), str(tree),
                      os.environ["TRANSPORT_PIN"], str(root), "worker"])
    executor = dict(type="slurm", compute_tags=[os.environ["FSAPT_GATE"]],
                    cores_per_worker=8, memory_per_worker=96, workers_per_node=1,
                    max_nodes=4, exclusive=False, partition="gpu-h200",
                    account="gts-cs207-chemx", walltime="08:00:00",
                    scheduler_options=["#SBATCH --qos=inferno", "#SBATCH --gres=gpu:h200:1",
                                       "#SBATCH --job-name=j8-w3-paid"],
                    scratch_directory="$TMPDIR", worker_init=[cmd],
                    environments={"use_manager_environment":True})
    source = Path.home()/"qca/pdb13k_saptpbe0/resources_pdb13k_large.yml"
    server = yaml.safe_load(source.read_text())["server"]
    server["fractal_uri"] = "http://127.0.0.1:27777"
    config = dict(cluster="amw_plre_h200", base_folder=str(root), server=server,
                  executors={"j8pool":executor}, update_frequency=15, max_idle_time=300,
                  parsl_run_dir=str(root/"parsl"), logfile=str(root/"logs/manager.log"))
    path = root/"manager.yml"
    with os.fdopen(os.open(path, os.O_WRONLY|os.O_CREAT|os.O_EXCL, 0o600), "w") as stream:
        yaml.safe_dump(config,stream)
    cfg = read_configuration([str(path)])
    assert cfg.max_idle_time == 300
    programs = discover_programs_conda(None)["qcengine.compute"]["programs"]
    assert programs.get("psi4-fsapt-cached") == "1.0"
    ex = build_executor("j8pool",cfg.executors["j8pool"])
    prov = ex.provider
    assert (ex.workers_per_node, prov.nodes_per_block, prov.max_blocks) == (1,1,4)
    assert prov.min_blocks == prov.init_blocks == 0
    prov.script_dir = str(root/"metadata")
    # Render the actual provider template. No real submit until the manager
    # receives tasks. Intercept only this test instance's submit command.
    with patch.object(prov,"execute_wait",return_value=(0,"Submitted batch job 12345","")) as mock:
        prov.submit("true",1,"preflight")
    sbatch, script = shlex.split(mock.call_args.args[0])
    assert sbatch == "sbatch"
    text = Path(script).read_text()
    for directive in ("--qos=inferno","--partition=gpu-h200","--gres=gpu:h200:1",
                      "--account=gts-cs207-chemx","--mem=96g","--cpus-per-task=8",
                      "--nodes=1","--ntasks-per-node=1","--time=480"):
        assert f"#SBATCH {directive}\n" in text, directive
    assert text.count("--qos=")==1 and "--exclusive" not in text and cmd in text
    subprocess.run(["bash","-n",script],check=True)
    route = subprocess.run(["sbatch","--test-only",script],capture_output=True,text=True)
    print((route.stdout+route.stderr).strip()[:320])
    assert not route.returncode and "partition gpu-h200" in route.stdout+route.stderr
    print("Verified psi4-fsapt-cached; max 4 blocks x 1 worker x 1 H200; wave 3 Inferno.")
    (root/"metadata/preflight.ok").write_text(os.environ["TRANSPORT_PIN"]+"\n")


if __name__=="__main__":
    configure(Path(sys.argv[1]).resolve())

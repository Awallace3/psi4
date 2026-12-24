"""Job-private credentials. Never archive the manager configuration."""
import os
from pathlib import Path
import sys
import yaml
from qcfractalcompute.apps.app_manager import discover_programs_conda
from qcfractalcompute.config import read_configuration

out = Path(sys.argv[1])
tmp = Path(os.environ["TMPDIR"])
source = Path.home() / "qca/pdb13k_saptpbe0/resources_pdb13k_large.yml"
server = yaml.safe_load(source.read_text())["server"]
server["fractal_uri"] = os.environ["QCA_URI"]
config = dict(cluster=os.environ["FSAPT_GATE"]+"_"+os.environ["SLURM_JOB_ID"], base_folder=str(tmp),
              logfile=str(out/"manager.log"), loglevel="INFO", update_frequency=10,
              max_idle_time=360 if os.environ.get("FSAPT_PILOT") else 60,
              parsl_run_dir=str(tmp/"parsl"), server=server,
              executors={"local":dict(type="local", max_workers=1, compute_tags=[os.environ["FSAPT_GATE"]],
                                      cores_per_worker=int(os.environ["SLURM_CPUS_PER_TASK"]),
                                      memory_per_worker=60, scratch_directory=str(tmp),
                                      environments={"use_manager_environment":True})})
path = tmp / "manager.yml"
with os.fdopen(os.open(path, os.O_WRONLY|os.O_CREAT|os.O_EXCL, 0o600), "w") as stream:
    yaml.safe_dump(config, stream)
read_configuration([str(path)])
programs = discover_programs_conda(None)["qcengine.compute"]["programs"]
assert programs.get("psi4-fsapt-cached") == "1.0", sorted(programs)
print("Dedicated cached-DF program discovered; single-worker tag",os.environ["FSAPT_GATE"],flush=True)

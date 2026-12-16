"""Register the dedicated harness only in this job's two QCFractal worker entry points."""
import os
import sys

if os.environ.get("FSAPT_GATE") and os.path.basename(sys.argv[0]) in ("qcengine_list.py", "qcengine_compute.py"):
    import qcengine
    from fsapt_worker import CachedFSAPT
    qcengine.register_program(CachedFSAPT())

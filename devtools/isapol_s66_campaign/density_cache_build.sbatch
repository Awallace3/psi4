#!/bin/bash
#SBATCH --job-name=ccasp-density-build
#SBATCH --account=gts-cs207-chemx
#SBATCH --partition=cpu-small
#SBATCH --qos=embers
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=04:00:00
#SBATCH --signal=TERM@60
#SBATCH --no-requeue
#SBATCH --output=/storage/project/r-cs207-0/awallace43/runs/ccasp-native-s66-isa-density-cache001/logs/build-%j.out
#SBATCH --error=/storage/project/r-cs207-0/awallace43/runs/ccasp-native-s66-isa-density-cache001/logs/build-%j.err
set -euo pipefail
P=/storage/project/r-cs207-0/awallace43
S=$P/gits/psi4.ccasp-isa-density-cache
R=$P/runs/ccasp-native-s66-isa-density-cache001
DEP=$P/miniconda/envs/p4cuest_sapt
OLD=$P/runs/ccasp-native-s66-qomp-fb11-build002/env
: "${SLURM_JOB_ID:?Only run in a Phoenix allocation}"
: "${CACHE_SOURCE_COMMIT:?Submission must pin source}"
test "$(git -C "$S" rev-parse HEAD)" = "$CACHE_SOURCE_COMMIT"
test -z "$(git -C "$S" status --porcelain --untracked-files=no)"
if [[ "${1:-}" != --payload ]]; then
    source "$S/devtools/isapol_s66_campaign/term_wait.sh"
    setsid srun --kill-on-bad-exit=1 /bin/bash "$S/devtools/isapol_s66_campaign/density_cache_build.sbatch" --payload &
    ccasp_wait_child "$!" 30
    printf 'COMPLETED source=%s job=%s\n' "$CACHE_SOURCE_COMMIT" "$SLURM_JOB_ID" > "$R/build-completed.txt"
    exit 0
fi
unset GCC_ROOT CPATH C_INCLUDE_PATH CPLUS_INCLUDE_PATH OBJC_INCLUDE_PATH LIBRARY_PATH
unset PYTHONPATH PYTHONHOME
export PATH="$DEP/bin:/opt/slurm/current/bin:/usr/bin:/bin"
export LD_LIBRARY_PATH="$DEP/lib:$OLD/lib"
export PYTHONNOUSERSITE=1
export MATH_ROOT="$DEP"
export TMPDIR="${SLURM_TMPDIR:-/storage/scratch1/3/awallace43/ccasp-density-build-$SLURM_JOB_ID}"
export SCRATCH="$TMPDIR" PSI_SCRATCH="$TMPDIR"
mkdir -p "$TMPDIR" "$R/build" "$R/test-work"
cd "$R/test-work"
printf 'source=%s job=%s host=%s qos=%s\n' "$CACHE_SOURCE_COMMIT" "$SLURM_JOB_ID" "$(hostname)" "${SLURM_JOB_QOS:-see-scontrol}"
scontrol show job "$SLURM_JOB_ID" -o
"$OLD/bin/python" -c 'import importlib.metadata as m; print({p: m.version(p) for p in ("qcelemental", "qcengine", "numpy", "scipy", "pytest", "optking")})'
# Reuse the validated production Python dependency stack. In particular, do
# not let the generic superbuild upgrade qcelemental/qcengine in the new stage.
"$DEP/bin/cmake" -S "$S" -B "$R/build" -G Ninja \
    -DCMAKE_INSTALL_PREFIX="$R/stage" \
    -DCMAKE_PREFIX_PATH="$DEP" \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_C_COMPILER="$DEP/bin/x86_64-conda-linux-gnu-cc" \
    -DCMAKE_CXX_COMPILER="$DEP/bin/x86_64-conda-linux-gnu-c++" \
    -DCMAKE_Fortran_COMPILER="$DEP/bin/x86_64-conda-linux-gnu-gfortran" \
    -DCMAKE_C_FLAGS="-march=x86-64-v3" \
    -DCMAKE_CXX_FLAGS="-march=x86-64-v3" \
    -DCMAKE_Fortran_FLAGS="-march=x86-64-v3" \
    -DPython_EXECUTABLE="$OLD/bin/python" \
    -DENABLE_XHOST=OFF -DENABLE_OPENMP=ON \
    -DCMAKE_INSIST_FIND_PACKAGE_Libint2=ON \
    -DCMAKE_INSIST_FIND_PACKAGE_Libxc=ON \
    -DCMAKE_INSIST_FIND_PACKAGE_gau2grid=ON \
    -DCMAKE_INSIST_FIND_PACKAGE_pybind11=ON \
    -DCMAKE_INSIST_FIND_PACKAGE_optking=ON \
    -DCMAKE_DISABLE_FIND_PACKAGE_qcelemental=ON -Dqcelemental_FOUND=TRUE \
    -DCMAKE_DISABLE_FIND_PACKAGE_qcengine=ON -Dqcengine_FOUND=TRUE \
    -DENABLE_qcmanybody=OFF -DENABLE_bse=OFF
"$DEP/bin/cmake" --build "$R/build" --target psi4-core -j 12
export PYTHONPATH="$R/build/stage/lib"
export EXPECTED_PSI4_ROOT="$R/build/stage/lib/psi4"
"$OLD/bin/python" -c 'import os, pathlib, psi4; p=pathlib.Path(psi4.__file__).resolve(); assert p.parent == pathlib.Path(os.environ["EXPECTED_PSI4_ROOT"]).resolve(), p; assert hasattr(psi4.core.IsaAController, "prepared_density_cache_enabled"); print("TESTED_PSI4", p)'
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
"$OLD/bin/python" -m pytest "$S/tests/pytests/test_isapol_native_performance.py" \
    -q --junitxml="$R/cache-tests-$SLURM_JOB_ID.xml"

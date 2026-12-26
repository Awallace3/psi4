#!/bin/bash
# Source in the login manager and in each one-GPU block. Never share scratch.
set -eo pipefail
umask 077
tree=${1:?tree} pin=${2:?pin} root=${3:?root} role=${4:?role}
p=/storage/project/r-cs207-0/awallace43
runtime=$p/runs/xgl-hfd4-3a7c83f0d0-v1/runtime.env
driver=$tree/devtools/fsapt_pilot
[[ $role == worker || $role == manager || $role == cluster ]]
[[ $(git -C "$tree" rev-parse HEAD) == "$pin" && -z $(git -C "$tree" status --porcelain) ]]
[[ $(sha256sum "$runtime" | cut -d' ' -f1) == a3e68dea17c14cc655186ba9671b6ce03241cf7380c3c0c5b2af0cd394ac78e7 ]]
source "$runtime"
export DRIVER_PIN=6d3b2365c7e776e3f1d18b0d6bc2e5f3697b0a7a BINARY_PIN=$binary_pin TRANSPORT_PIN=$pin
git -C "$tree" diff --exit-code 69ecaace7e08aea7309bc41b9ccd0d240b44ae09 "$pin" -- \
    devtools/fsapt_pilot/bridge/{water.py,df_workspace.py}
if [[ $role != cluster ]]; then
    git -C "$tree" diff --exit-code 69ecaace7e08aea7309bc41b9ccd0d240b44ae09 "$pin" -- devtools/fsapt_pilot/run.py
fi
[[ $binary_pin == 3a7c83f0d050863f8b498609d0aa017998b26cd3 ]]
build=$p/runs/xgl-hfd4-3a7c83f0d0-v1/build/17104289
export PSIPATH="$root/basis" STAGE="$build/obj/stage" FSAPT_GATE=amw_j8_pool_d2b_v1
[[ -f $build/BUILD_COMPILED_OK && $(<"$build/BUILT_FROM") == "$binary_pin" && -x $STAGE/bin/psi4 ]]
[[ $(git -C "$src" rev-parse HEAD) == "$binary_pin" && -z $(git -C "$src" status --porcelain) ]]
[[ $(sha256sum "$PSIPATH/anionaug.gbs" | cut -d' ' -f1) == beea77c838008369b21ef544fcc9bc62102604eaf205950badfc73c4890ad727 ]]
[[ $(sha256sum "$cuda/lib/libcuest.so.0.3.0" | cut -d' ' -f1) == "$cuest_hash" ]]
if [[ $role != manager ]]; then
    [[ ${SLURM_CPUS_PER_TASK:?} == 8 && ${CUDA_VISIBLE_DEVICES:?} != *,* ]]
    export FSAPT_LOG_DIR="$root/results/${SLURM_JOB_ID:?}"
    mkdir "$FSAPT_LOG_DIR"
    scontrol show job "$SLURM_JOB_ID" -o > "$FSAPT_LOG_DIR/job.txt"
    if [[ $role == cluster ]]; then
        grep -q 'QOS=inferno ' "$FSAPT_LOG_DIR/job.txt"
        export FSAPT_GATE=amw_j8_qm_cluster_pbe0_d2b_v1
    else
        grep -q 'QOS=embers ' "$FSAPT_LOG_DIR/job.txt"
    fi
    grep -q 'gres/gpu:h200=1' "$FSAPT_LOG_DIR/job.txt"
    gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader)
    ecc=$(nvidia-smi --query-gpu=ecc.errors.uncorrected.volatile.total --format=csv,noheader | tr -d ' ')
    echo "GPU=$gpu ECC=$ecc pin=$pin job=$SLURM_JOB_ID"
    [[ $gpu == *H200* && $ecc == 0 ]]
    # Do not accept a manager-side TMPDIR inherited from sbatch --export.
    base=${SLURM_TMPDIR:-/tmp}
    [[ -d $base && $base != /storage/* ]] || base=/tmp
    TMPDIR=$(mktemp -d "$base/j8-$SLURM_JOB_ID.XXXXXXXX")
    [[ $(stat -f -c %T "$TMPDIR") =~ ^(xfs|ext2/ext3|ext4|tmpfs|btrfs)$ ]]
    nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used,memory.total --format=csv,nounits -l 2 > "$FSAPT_LOG_DIR/gpu.csv" &
    sampler=$!
    trap 'kill "$sampler" 2>/dev/null || :' EXIT
    export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
else
    [[ $(hostname -s) == login-phoenix-gnr-2 && -z ${SLURM_JOB_ID:-} ]]
    unset FSAPT_LOG_DIR
    TMPDIR=$root/manager-tmp
    export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
fi
export TMPDIR SCRATCH="$TMPDIR" PSI_SCRATCH="$TMPDIR"
export PATH="$envp/bin:$cuda/bin:/opt/slurm/current/bin:/usr/bin:/bin"
export LD_PRELOAD="$xc/lib64/libxc.so.15"
for lib in libcuest.so.0 libcudart.so.13 libnvrtc.so.13 libcublas.so.13 libcublasLt.so.13 libcusparse.so.12 libcusolver.so.12 libnvJitLink.so.13; do
    export LD_PRELOAD="${LD_PRELOAD} $cuda/lib/$lib"
done
export LD_LIBRARY_PATH="$cuda/lib:$cuda/targets/x86_64-linux/lib:$xc/lib64:$envp/lib"
export PSIDATADIR="$STAGE/share/psi4" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$STAGE/lib:$envp/lib/python3.13/site-packages"
export PSI4_CUEST_SCF_TIMERS=1 OPENBLAS_NUM_THREADS=1
api=$("$STAGE/bin/psi4" --psiapi)
eval "$api"
export PYTHONPATH="$driver/bridge:$PYTHONPATH"
for prog in sbatch squeue scontrol process_worker_pool.py interchange.py qcfractal-compute-manager; do
    command -v "$prog" >/dev/null
done
if [[ $role != manager ]]; then
    (cd "$TMPDIR" && env -u FSAPT_LOG_DIR "$envp/bin/python" -P -m pytest --noconftest -p no:cacheprovider -q -c /dev/null "$driver/bridge/test_transport.py")
    echo "Cached DF worker ready: $SLURM_JOB_ID"
fi

#!/usr/bin/env bash
#SBATCH --signal=TERM@90
#SBATCH --qos=embers
# Pass worktree, commit, private run root, case, frame, method, environment.
set -euo pipefail
umask 077
tree=$1 pin=$2 root=$3 arm=$4 frame=$5
out="$root/results/$SLURM_JOB_ID"
mkdir "$out"
cd "$out"
scontrol show job "$SLURM_JOB_ID" -o | tee job.txt | tr ' ' '\n' | grep -E '^(QOS|Account|Partition|NodeList|AllocTRES)='
printf 'Arguments: %q\n' "$@"
[[ $(git -C "$tree" rev-parse HEAD) == "$pin" && -z $(git -C "$tree" status --porcelain) ]]
source "$root/runtime.env"
grep -q 'QOS=embers ' job.txt
build="$root/build/$(<"$root/metadata/build.id")"
[[ -f $build/BUILD_COMPILED_OK && $(<"$build/BUILT_FROM") == "$binary_pin" && -x $build/obj/stage/bin/psi4 ]]
[[ $(git -C "$src" rev-parse HEAD) == "$binary_pin" && -z $(git -C "$src" status --porcelain) ]]
export DRIVER_PIN=$pin BINARY_PIN=$binary_pin
export STAGE="$build/obj/stage"
gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader)
ecc=$(nvidia-smi --query-gpu=ecc.errors.uncorrected.volatile.total --format=csv,noheader | tr -d ' ')
echo "GPU=$gpu ECC=$ecc STAGE=$STAGE PIN=$binary_pin"
[[ $gpu == *H200* && $ecc == 0 ]]
base=${SLURM_TMPDIR:-${TMPDIR:-/tmp}}
[[ -d "$base" && $base != /storage/* ]] || base=/tmp
TMPDIR=$(mktemp -d "$base/fsapt-$SLURM_JOB_ID.XXXXXXXX")
export TMPDIR SCRATCH="$TMPDIR" PSI_SCRATCH="$TMPDIR"
[[ $(stat -f -c %T "$TMPDIR") =~ ^(xfs|ext2/ext3|ext4|tmpfs|btrfs)$ ]]
df -h "$TMPDIR"
nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used,memory.total --format=csv,nounits -lms 500 > gpu.csv &
sampler=$!
cleanup() {
    kill "$sampler" 2>/dev/null || :
    rm -rf -- "$TMPDIR"
}
trap cleanup EXIT
stop() {
    if [[ -n ${child:-} ]]; then kill -TERM "$child" 2>/dev/null || :; wait "$child" || :; fi
    exit 143
}
trap stop TERM INT
cp -r "$root/inputs" "$TMPDIR/"
(cd "$TMPDIR" && sha256sum inputs/*/*/*) > inputs.sha256
[[ $(sha256sum inputs.sha256 | cut -d' ' -f1) == "$input_hash" ]]
[[ $(sha256sum "$cuda/lib/libcuest.so.0.3.0" | cut -d' ' -f1) == "$cuest_hash" ]]
export PATH="$envp/bin:$cuda/bin:/usr/bin:/bin"
export LD_PRELOAD="$xc/lib64/libxc.so.15"
for lib in libcuest.so.0 libcudart.so.13 libnvrtc.so.13 libcublas.so.13 libcublasLt.so.13 libcusparse.so.12 libcusolver.so.12 libnvJitLink.so.13; do
    export LD_PRELOAD="${LD_PRELOAD} $cuda/lib/$lib"
done
export LD_LIBRARY_PATH="$cuda/lib:$cuda/targets/x86_64-linux/lib:$xc/lib64:$envp/lib"
export PSIDATADIR="$STAGE/share/psi4" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$STAGE/lib:$envp/lib/python3.13/site-packages"
export PSI4_CUEST_SCF_TIMERS=1 OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK OPENBLAS_NUM_THREADS=1
api=$("$STAGE/bin/psi4" --psiapi)
eval "$api"
cd "$TMPDIR"
run() {
    local dest="$out/$1-$2-$3"
    "$envp/bin/python" -u -P "$tree/devtools/fsapt_pilot/run.py" "$TMPDIR/inputs" "$dest" "$arm" "$frame" "$@" &
    child=$!
    wait "$child" || return $?
    child=
    [[ -s "$dest/result.json" && -s "$dest/groups.json" && -s "$dest/fragments.npz" ]]
}
[[ $6 == hf ]]
if [[ $arm == water ]]; then
    rc=0
    for env in iso mm; do
        run hf "$env" gpu || rc=1
    done
    [[ $rc == 0 ]]
else
    [[ $arm == mixed && ($7 == mm || $7 == iso) ]]
    mkdir "$out/preflight"
    (out=$out/preflight; arm=water; run "$6" "$7" gpu)
    run "$6" "$7" gpu
    [[ -s "$out/$6-$7-gpu/subgroups.json" ]]
fi
touch "$out/COMPLETED"

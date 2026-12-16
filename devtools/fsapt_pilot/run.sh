#!/usr/bin/env bash
#SBATCH --signal=TERM@90
#SBATCH --qos=embers
# One allocation: direct water reference then real QCFractal local worker.
set -euo pipefail
umask 077
tree=$1 pin=$2 root=$3 tag=$4 hop=$5
[[ $tag =~ ^amw_fsapt_water_[a-z0-9_]+$ ]]
export FSAPT_GATE=$tag
driver=$tree/devtools/fsapt_pilot
out="$root/results/$SLURM_JOB_ID"
mkdir "$out"
cd "$out"
scontrol show job "$SLURM_JOB_ID" -o | tee job.txt | tr ' ' '\n' | grep -E '^(QOS|Account|Partition|NodeList|AllocTRES)='
printf 'Arguments: %q\n' "$@"
[[ $(git -C "$tree" rev-parse HEAD) == "$pin" && -z $(git -C "$tree" status --porcelain) ]]
[[ $(sha256sum "$6" | cut -d' ' -f1) == a3e68dea17c14cc655186ba9671b6ce03241cf7380c3c0c5b2af0cd394ac78e7 ]]
source "$6"
[[ $binary_pin == 3a7c83f0d050863f8b498609d0aa017998b26cd3 ]]
grep -q 'QOS=embers ' job.txt
build="$p/runs/xgl-hfd4-3a7c83f0d0-v1/build/17104289"
[[ -f $build/BUILD_COMPILED_OK && $(<"$build/BUILT_FROM") == "$binary_pin" && -x $build/obj/stage/bin/psi4 ]]
[[ $(git -C "$src" rev-parse HEAD) == "$binary_pin" && -z $(git -C "$src" status --porcelain) ]]
export DRIVER_PIN=4f00b256fa7dc29cf8d7f00a3cfaf47698b69ce4 BINARY_PIN=$binary_pin TRANSPORT_PIN=$pin
git -C "$tree" diff --exit-code "$DRIVER_PIN" "$pin" -- devtools/fsapt_pilot/run.py devtools/fsapt_pilot/bridge/water.py
[[ $(sha256sum "$PSIPATH/anionaug.gbs" | cut -d' ' -f1) == 068ce39d892e5db752fac1594c36cbbd07f86054a2c7b5f52a3b77139d206e6a ]]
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
    if [[ -n ${tunnel:-} ]]; then kill "$tunnel" 2>/dev/null || :; fi
    kill "$sampler" 2>/dev/null || :
    rm -rf -- "$TMPDIR"
}
trap cleanup EXIT
stop() {
    if [[ -n ${child:-} ]]; then kill -TERM "$child" 2>/dev/null || :; wait "$child" || :; fi
    exit 143
}
trap stop TERM INT
port=$((20000+RANDOM%10000))
export QCA_URI=http://127.0.0.1:$port
ssh -nNT -o BatchMode=yes -o StrictHostKeyChecking=accept-new -o ExitOnForwardFailure=yes \
    -o ServerAliveInterval=30 -L "127.0.0.1:$port:127.0.0.1:27777" "$hop" &
tunnel=$!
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
export PYTHONPATH="$driver/bridge:$PYTHONPATH"
"$envp/bin/python" -P -m pytest --noconftest -p no:cacheprovider -q -c /dev/null "$driver/bridge/test_transport.py"
"$envp/bin/python" -P "$driver/bridge/water.py" "$TMPDIR/inputs"
"$envp/bin/python" -P "$driver/manager.py" "$out"
run() {
    local dest="$out/$1-$2" src="$TMPDIR/inputs/$1"
    mkdir "$TMPDIR/$1-$2"
    cd "$TMPDIR/$1-$2"
    "$envp/bin/python" -u -P "$driver/run.py" "$src" "$dest" mixed "$2" &
    child=$!
    wait "$child" || return $?
    child=
    [[ -s "$dest/result.json" && -s "$dest/groups.json" && -s "$dest/fragments.npz" ]]
}
for field in forward reverse; do
    for method in hf pbe0; do
        run "$field" "$method"
    done
done
touch "$out/DIRECT_OK"
cd "$TMPDIR"
"$envp/bin/qcfractal-compute-manager" --config="$TMPDIR/manager.yml" &
child=$!
wait "$child"
child=
touch "$out/MANAGER_EXITED"
# Final PASS requires independent retrieval via QCPortal and numerical comparison.

#!/bin/bash
#SBATCH --job-name=j8-iso-pbe0
#SBATCH --partition=gpu-h200
#SBATCH --qos=inferno
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --signal=TERM@120
set -eo pipefail
umask 077
hop=${4:?login node} mode=${5:?pilot or manager}
[[ $mode == pilot || $mode == manager ]]
if [[ $mode == manager ]]; then
    [[ $(<"$3/metadata/pilot.ok") == "$2" ]]
else
    # Leave time for independent QCArchive retrieval and release of the queue.
    export FSAPT_PILOT=1
fi
source "$1/devtools/fsapt_pilot/pool_env.sh" "$1" "$2" "$3" cluster
set -u
cd "$TMPDIR"
cleanup() {
    if [[ -n ${tunnel:-} ]]; then kill "$tunnel" 2>/dev/null || :; fi
    kill "$sampler" 2>/dev/null || :
    rm -f -- "$TMPDIR/manager.yml"
}
stop() {
    if [[ -n ${child:-} ]]; then kill -TERM "$child" 2>/dev/null || :; wait "$child" || :; fi
    exit 143
}
trap cleanup EXIT
trap stop TERM INT
port=$((20000+RANDOM%10000))
export QCA_URI=http://127.0.0.1:$port
env -u LD_LIBRARY_PATH -u LD_PRELOAD /usr/bin/ssh -nNT -o BatchMode=yes -o StrictHostKeyChecking=accept-new \
    -o ExitOnForwardFailure=yes -o ServerAliveInterval=30 \
    -L "127.0.0.1:$port:127.0.0.1:27777" "$hop" &
tunnel=$!
"$envp/bin/python" -P "$driver/manager.py" "$FSAPT_LOG_DIR"
kill -0 "$tunnel"
"$envp/bin/qcfractal-compute-manager" --config="$TMPDIR/manager.yml" &
child=$!
wait "$child"
child=
touch "$FSAPT_LOG_DIR/$mode.ok"

#!/bin/bash
set -eo pipefail
umask 077
mode=$1
tree=$2
pin=$3
root=$4
cd "$root"
[[ $(curl -sS --max-time 10 -o /dev/null -w '%{http_code}' http://127.0.0.1:27777/api/v1/information) == 401 ]]
source "$tree/devtools/fsapt_pilot/pool_env.sh" "$tree" "$pin" "$root" manager
if [[ $mode == check ]]; then
    "$envp/bin/python" -P "$driver/pool.py" "$root"
elif [[ $mode == start ]]; then
    [[ $(<metadata/preflight.ok) == "$pin" && $(stat -c %a manager.yml) == 600 ]]
    used=$(squeue -u "$USER" -r -h -n j8-pool,j8-w3-paid | wc -l)
    (( used == 0 ))
    mkdir metadata/launched
    setsid nohup "$envp/bin/qcfractal-compute-manager" --config="$root/manager.yml" \
        > "$root/logs/launch.log" 2>&1 < /dev/null &
    echo "$!" | tee metadata/launched/pid
else
    exit 2
fi

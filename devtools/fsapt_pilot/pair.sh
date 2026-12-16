#!/bin/bash
#SBATCH --signal=TERM@30
#SBATCH --qos=embers
set -euo pipefail
umask 077
tree=$1 pin=$2 root=$3 target=$4 hop=$5 runtime=$6
[[ $target =~ ^(thrombin|tyk2|cdk2|ptp1b)$ ]]
# A new submission must specify a new, explicit cutoff (epoch seconds).
cutoff=${7:?latest approved end time}
[[ $cutoff =~ ^[0-9]+$ && ${SLURM_JOB_END_TIME:-} =~ ^[0-9]+$ ]]
(( $(date +%s) < SLURM_JOB_END_TIME && SLURM_JOB_END_TIME <= cutoff ))
IFS=, read -ra gpus <<< "$CUDA_VISIBLE_DEVICES"
[[ ${#gpus[@]} == 2 && ${gpus[0]} != "${gpus[1]}" ]]
export CUDA_DEVICE_ORDER=PCI_BUS_ID
echo "Allocated CUDA devices: ${gpus[*]}"
children=()
stop() {
    kill -TERM "${children[@]}" || :
    wait || :
    exit 143
}
trap stop TERM INT
for fn in pbe0 hf; do
    CUDA_VISIBLE_DEVICES=${gpus[${#children[@]}]} bash "$tree/devtools/fsapt_pilot/run.sh" \
        "$tree" "$pin" "$root" "amw_j8_${target}_${fn}_v1" "$hop" "$runtime" &
    children+=("$!")
done
rc=0
for pid in "${children[@]}"; do wait "$pid" || rc=1; done
exit "$rc"

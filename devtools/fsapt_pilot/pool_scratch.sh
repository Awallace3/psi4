#!/bin/bash
# Sourced by the Parsl batch shell, before Python caches tempfile.gettempdir().
j8_probe() {
    local probe
    probe=$(mktemp "$TMPDIR/.probe.XXXXXXXX") || return 1
    printf 'ok\n' > "$probe" && rm -- "$probe"
}

j8_scratch() {
    local base=$1
    [[ ${SLURM_JOB_ID:?} =~ ^[0-9]+$ && $base == /* ]] || return 1
    mkdir -p -m 700 "$base" || return 1
    [[ -O $base && ! -L $base && $(stat -c %a "$base") == 700 ]] || return 1
    TMPDIR=$(mktemp -d "$base/$SLURM_JOB_ID.XXXXXXXX") || return 1
    export TMPDIR TMP="$TMPDIR" TEMP="$TMPDIR" SCRATCH="$TMPDIR" PSI_SCRATCH="$TMPDIR"
    j8_probe
}

j8_watch() {
    local owner=$1
    while kill -0 "$owner" 2>/dev/null; do
        if ! j8_probe; then
            echo "$(date -Is) job=$SLURM_JOB_ID scratch unavailable: $TMPDIR" >&2
            # Interrupt only the batch shell waiting for this worker. Do not
            # leave a broken process consuming and failing prefetched tasks.
            kill -USR1 "$owner"
            return 1
        fi
        sleep 5
    done
}

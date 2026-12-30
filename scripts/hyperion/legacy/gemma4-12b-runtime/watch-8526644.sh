#!/usr/bin/env bash
set -uo pipefail

job=8526644
repo=/scratch/asalem/repos/SDPO
output="$repo/.slurm/sdpo-gemma12b-8gpu-$job.out"
error="$repo/.slurm/sdpo-gemma12b-8gpu-$job.err"
previous=
training_seen=false

while true; do
    interval=60
    if row=$(squeue -h -j "$job" -o '%T|%R|%S' 2>/dev/null) && [[ -n "$row" ]]; then
        state=${row%%|*}
        [[ "$state" != PENDING ]] || interval=300
    else
        row=$(sacct -n -P -X -j "$job" -o State,ExitCode,NodeList 2>/dev/null | head -n 1)
        row=${row:-Accounting unavailable}
        state=${row%%|*}
    fi
    if [[ "$row" != "$previous" ]]; then
        printf '%s %s\n' "$(date -Is)" "$row"
        previous=$row
    fi
    if [[ "$training_seen" == false && -r "$output" ]] &&
        rg -q 'step:1([[:space:]]|$)|step[[:space:]]*1[[:space:]]*/|Training Progress:.*[[:space:]]1/' "$output"; then
        printf '%s Training progress detected\n' "$(date -Is)"
        training_seen=true
    fi
    case "$state" in
        COMPLETED|FAILED|CANCELLED*|TIMEOUT|OUT_OF_MEMORY|NODE_FAIL|BOOT_FAIL|DEADLINE|PREEMPTED|REVOKED)
            for path in "$output" "$error"; do
                if [[ -r "$path" ]]; then
                    printf '\n%s\n' "$path"
                    tail -n 35 "$path"
                fi
            done
            break
            ;;
    esac
    sleep "$interval"
done

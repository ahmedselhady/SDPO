#!/bin/bash
set -euo pipefail
export RAY_DEDUP_LOGS=0
export NOTIFY=$HOME/bin/slack_notify.py
test -x "$NOTIFY"
export PROBE=$PWD/.slurm/rank28
if [[ ${1:-} == submit ]]; then
    job=$(sbatch --parsable --account=hitz-exclusive --partition=hitz-exclusive --gres=gpu:4 --cpus-per-task=32 --mem=384G --time=00:35:00 --job-name=xs-rank --output="$PROBE/%j.log" "$PROBE/run.sh")
    echo "$job"
    "$NOTIFY" "Submitted E4B probability diagnostic $job (no training)" || true
    exit
fi
trap 'rc=$?; "$NOTIFY" "E4B probability diagnostic $SLURM_JOB_ID finished with exit $rc" || true' EXIT
"$NOTIFY" "Started E4B probability diagnostic $SLURM_JOB_ID on $(hostname)" || true
base=(checkpoints/*224154)
set -a
source "${base[0]}/settings.env"
set +a
export SDPO_DIR=$PWD DATA_DIR=$PWD/${base[0]}/data GEMMA_LORA=1 LOCAL_ONLY=1 VALIDATE_FIRST=False RESUME_MODE=disable
export TRAIN_GROUPS_PER_BATCH=2 ROLLOUTS_PER_PROMPT=2 PYTHONPATH="$PROBE:$PWD${PYTHONPATH:+:$PYTHONPATH}"
unset SDPO_ENV
nvidia-smi --query-gpu=name,uuid --format=csv
for phase in 4sdpo; do
    export EXPERIMENT=$phase CHECKPOINT_DIR=$PROBE/$phase
    if [[ $phase != hf ]]; then
        export SDPO_GPUS_PER_NODE=${phase:0:1} POLICY_LOSS_MODE=${phase:1}
    fi
    if [[ $phase == 2sdpo ]]; then
        IFS=, read -ra dev <<< "${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
        export CUDA_VISIBLE_DEVICES=${dev[0]},${dev[1]}
    fi
    echo "Starting $phase"
    bash "$PROBE/phase.sh"
    test -s "$PROBE/$phase-on-4sdpo.pt"
done

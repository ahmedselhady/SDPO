#!/bin/bash
set -euo pipefail
export NOTIFY=$HOME/bin/slack_notify.py PROBE=$PWD/.slurm/peer2lr1
test -x "$NOTIFY"
if [[ ${1:-} == submit ]]; then
    job=$(sbatch --parsable --partition=hitz-exclusive --account=hitz-exclusive --gres=gpu:8 --cpus-per-task=32 --mem=768G --time=10-00:00:00 --job-name=xs-peer2lr1 --output="$PROBE/%j.log" "$PROBE/run.sh")
    echo "$job"
    "$NOTIFY" "Submitted E4B XSDPO peer2lr1 full 64x4 $job through step 50" || true
    exit
fi
trap 'rc=$?; "$NOTIFY" "E4B peer2lr1 full 64x4 $SLURM_JOB_ID finished with exit $rc" || true' EXIT
base=(checkpoints/*224154)
set -a
source "$PROBE/settings.env"
set +a
export EXPERIMENT=XSDPO-E4B-rope-peer2lr1-full-64x4-$SLURM_JOB_ID
export CHECKPOINT_DIR=$PWD/checkpoints/$EXPERIMENT
export SDPO_DIR=$PWD DATA_DIR=$PWD/${base[0]}/data GEMMA_LORA=0 LOCAL_ONLY=1 RESUME_MODE=disable
export PYTHONPATH="$PROBE:$PWD${PYTHONPATH:+:$PYTHONPATH}" RAY_DEDUP_LOGS=0
unset SDPO_ENV
mkdir -p "$CHECKPOINT_DIR"
cp "$PROBE/settings.env" "$CHECKPOINT_DIR/"
bash "$PROBE/phase.sh"

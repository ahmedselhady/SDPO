#!/bin/bash
set -euo pipefail
export NOTIFY=$HOME/bin/slack_notify.py PROBE=$PWD/.slurm/fixed28
test -x "$NOTIFY"
if [[ ${1:-} == submit ]]; then
    job=$(sbatch --parsable --partition=hitz-exclusive --account=hitz-exclusive --gres=gpu:4 --cpus-per-task=32 --mem=384G --time=1-00:00:00 --job-name=xs-fixed --output="$PROBE/%j.log" "$PROBE/run.sh")
    echo "$job"
    "$NOTIFY" "Submitted E4B XSDPO RoPE fix comparison $job through step 50" || true
    exit
fi
trap 'rc=$?; "$NOTIFY" "E4B fixed comparison $SLURM_JOB_ID finished with exit $rc" || true' EXIT
base=(checkpoints/*224154)
set -a
source "${base[0]}/settings.env"
set +a
export EXPERIMENT=XSDPO-E4B-rope-fixed-$SLURM_JOB_ID
export CHECKPOINT_DIR=$PWD/checkpoints/$EXPERIMENT
export SDPO_DIR=$PWD DATA_DIR=$PWD/${base[0]}/data GEMMA_LORA=1 LOCAL_ONLY=1 RESUME_MODE=disable
export PYTHONPATH="$PROBE:$PWD${PYTHONPATH:+:$PYTHONPATH}" RAY_DEDUP_LOGS=0
unset SDPO_ENV
mkdir -p "$CHECKPOINT_DIR"
cp "${base[0]}/settings.env" "$CHECKPOINT_DIR/"
bash "$PROBE/phase.sh"

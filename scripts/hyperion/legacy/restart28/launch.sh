#!/bin/bash
set -euo pipefail
export NOTIFY=$HOME/bin/slack_notify.py WORKDIR=$PWD SDPO_DIR=$PWD GEMMA_LORA=1 LOCAL_ONLY=1
test -x "$NOTIFY"
export PROBE=$PWD/.slurm/restart28 PYTHONPATH="$PWD/.slurm/restart28:$PWD${PYTHONPATH:+:$PYTHONPATH}" RAY_DEDUP_LOGS=0
unset SDPO_ENV
case "$1" in
12B)
    export EXPERIMENT=XSDPO-gemma4-12B-it-lora32-2000x6-n16-lr1e-5-rope-fixed-20261228
    export CHECKPOINT_DIR=$PWD/checkpoints/$EXPERIMENT
    mkdir "$CHECKPOINT_DIR"
    bash scripts/hyperion/train_lora.sh --dry-run google/gemma-4-12B-it | tail -n +2 > "$CHECKPOINT_DIR/settings.env"
    cp scripts/hyperion/train_lora.sh "$CHECKPOINT_DIR/launcher.sh"
    cp scripts/hyperion/xsdpo.sh "$CHECKPOINT_DIR/submit.sh"
    sed -i 's/job=$("${submit\[@\]}" --constraint=a100/job=$(sbatch --parsable --partition=hitz-exclusive --account=hitz-exclusive --time=10-00:00:00/' "$CHECKPOINT_DIR/submit.sh"
    src=(checkpoints/*220637)
    opts=(--gres=gpu:8 --mem=768G --cpus-per-task=32)
    export RESUME_MODE=auto RESUME_STEP=0
    ;;
E4B)
    export EXPERIMENT=XSDPO-E4B-rope-fixed-8959255
    export CHECKPOINT_DIR=$PWD/checkpoints/$EXPERIMENT
    src=(checkpoints/*224154)
    cp "${src[0]}"/{submit.sh,launcher.sh} "$CHECKPOINT_DIR/"
    opts=(--gres=gpu:4 --mem=384G --cpus-per-task=32 --dependency=afterok:8959255 --kill-on-invalid-dep=yes)
    export RESUME_MODE=auto RESUME_STEP=50
    ;;
esac
test ! -e "$CHECKPOINT_DIR/jobs.log"
set -a
source "$CHECKPOINT_DIR/settings.env"
set +a
if [[ $1 == E4B ]]; then export VALIDATE_FIRST=False; fi
export DATA_DIR=$CHECKPOINT_DIR/data ROLLOUT_DATA_DIR=$CHECKPOINT_DIR/rollouts
mkdir "$DATA_DIR"
cp "${src[0]}"/data/*.parquet "$DATA_DIR/"
(cd "$DATA_DIR" && sha256sum train.parquet test.parquet >data.sha256)
cp .slurm/fixed28/phase.sh "$CHECKPOINT_DIR/worker.slurm"
sed -i '/^cd "\$PROBE"/a if (( RESUME_STEP > 0 )); then test "$(cat "$CHECKPOINT_DIR/latest_checkpointed_iteration.txt")" = "$RESUME_STEP" && test -d "$CHECKPOINT_DIR/global_step_$RESUME_STEP/actor" || exit 1; fi' "$CHECKPOINT_DIR/worker.slurm"
grep -q 'NOTIFY=.*slack_notify.py' "$CHECKPOINT_DIR/worker.slurm"
grep -q 'job=$(sbatch .*partition=hitz-exclusive' "$CHECKPOINT_DIR/submit.sh"
bash -n "$CHECKPOINT_DIR/worker.slurm"
bash -n "$CHECKPOINT_DIR/submit.sh"
job=$(sbatch --parsable --partition=hitz-exclusive --account=hitz-exclusive --time=10-00:00:00 "${opts[@]}" --job-name="xs-${MODEL_PATH##*/}" "$CHECKPOINT_DIR/worker.slurm")
echo "$EXPERIMENT $job"
"$NOTIFY" "Submitted $EXPERIMENT job $job from step $RESUME_STEP on HITZ" || true
follow=$(sbatch --parsable --partition=general --account=hitz --dependency="afterany:$job" --time=02:00:00 --mem=180G --cpus-per-task=8 --job-name=xs-follow --output=.slurm/%x-%j.log "$CHECKPOINT_DIR/submit.sh" --after "$job")
echo "$job $follow $RESUME_STEP" | tee "$CHECKPOINT_DIR/jobs.log"

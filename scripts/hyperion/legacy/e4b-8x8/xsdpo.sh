#!/bin/bash
# Shared submitter and Slurm continuation handler for train_{lora,full}.sh.
set -euo pipefail

fail() { echo "$*" >&2; exit 1; }
dry_run=0
case ${1:-} in
    --after)
        previous=$2
        cd "$WORKDIR"
        # Older Slurm jobs exported GEMMA_LORA before TRAIN_MODE existed.
        if [[ ${GEMMA_LORA:-0} == 1 ]]; then TRAIN_MODE=lora; else TRAIN_MODE=full; fi
        ;;
    --gemma-lora|--lora) shift; exec bash "$(dirname "$0")/train_lora.sh" "$@" ;;
    --full) shift; exec bash "$(dirname "$0")/train_full.sh" "$@" ;;
    --submit)
        shift
        cd "$(dirname "$0")/../.."
        unset previous
        if [[ ${1:-} == --dry-run ]]; then dry_run=1; shift; fi
        export WORKDIR=$PWD RUN_ID=${RUN_ID:-$(date +%Y%m%d-%H%M%S)}
        export TRAIN_SEED=${TRAIN_SEED:-42}
        ;;
    *) exec bash "$(dirname "$0")/train_full.sh" "$@" ;;
esac

base=$PWD/scripts/hyperion
runtime=$PWD/.slurm/gemma4-12b-runtime
export SDPO_CONTAINER_IMAGE=$runtime/vllm-v0.23.0.sif
export SDPO_CONTAINER_ENV=/scratch/asalem/SDPO-qwen35-container-venv
unset SDPO_ENV
export TRAIN_MODE SDPO_DIR=$PWD
export LANGUAGES=bn,en,es,te,th,zh TRAIN_GROUPS_PER_BATCH=8
export MAX_RESPONSE_TOKENS=4096 SDPO_NNODES=1 ROLLOUT_TP=1
export POLICY_LOSS_MODE=sdpo SOLUTION_REFERENCE_LANGUAGE=en_only SDPO_ALPHA=1.0
export RESUME_MODE=auto SAVE_FREQ=10 TEST_ALL_LANGUAGES=1 KEEP_ACTOR=2 LOCAL_ONLY=1
export SOURCE_DATASET=ahmedselhady/mAceReason-Math USE_KL_LOSS=True KL_LOSS_COEF=0.001 GRPO_ON_SUCCESS=False
[[ $RUN_ID =~ ^[a-zA-Z0-9_-]+$ && $LEARNING_RATE =~ ^[0-9]+([.][0-9]+)?([eE][-+]?[0-9]+)?$ ]] || fail "Invalid RUN_ID or LEARNING_RATE"
[[ ${TRAIN_SEED:-42} =~ ^(0|[1-9][0-9]*)$ ]] || fail "Invalid TRAIN_SEED"
for setting in MAX_TRAIN_GROUPS ROLLOUTS_PER_PROMPT TEST_FREQ; do
    [[ ${!setting} =~ ^[1-9][0-9]*$ ]] || fail "Invalid $setting"
done
(( MAX_TRAIN_GROUPS % TRAIN_GROUPS_PER_BATCH == 0 && ROLLOUTS_PER_PROMPT >= 2 )) || fail "Use whole eight-problem batches and at least two rollouts"
final_step=$((MAX_TRAIN_GROUPS / TRAIN_GROUPS_PER_BATCH))
submit=(sbatch --parsable --partition=general --account=hitz)
export SDPO_GPUS_PER_NODE=${SDPO_GPUS_PER_NODE:-8}
if [[ $TRAIN_MODE == full ]]; then SDPO_GPUS_PER_NODE=8; fi
resources=(--gres=gpu:$SDPO_GPUS_PER_NODE)
case $SDPO_GPUS_PER_NODE in
    2) resources+=(--cpus-per-task=16 --mem=192G) ;;
    4) resources+=(--cpus-per-task=32 --mem=384G) ;;
    8) ;;
    *) fail "Use 2, 4 or 8 GPUs" ;;
esac
worker=$base/train/train_sdpo_macereason_500_8gpu.slurm

# Only record public experiment settings. Never dump the login shell or .env.
settings() {
    local key
    for key in TRAIN_MODE MODEL_PATH SOURCE_DATASET TRAIN_SEED LANGUAGES MAX_TRAIN_GROUPS TRAIN_GROUPS_PER_BATCH \
        ROLLOUTS_PER_PROMPT MAX_RESPONSE_TOKENS LEARNING_RATE LORA_RANK LORA_ALPHA POLICY_LOSS_MODE SDPO_ALPHA \
        USE_KL_LOSS KL_LOSS_COEF GRPO_ON_SUCCESS SOLUTION_REFERENCE_LANGUAGE VALIDATE_FIRST TEST_FREQ TEST_ALL_LANGUAGES \
        SAVE_FREQ KEEP_ACTOR SDPO_NNODES ROLLOUT_TP SDPO_CONTAINER_IMAGE SDPO_CONTAINER_ENV; do
        printf '%s=%q\n' "$key" "${!key}"
    done
    echo "SDPO_GPUS_PER_NODE=$SDPO_GPUS_PER_NODE"
    echo "TOTAL_STEPS=$final_step"
}

train() {
    local worker_script=$worker follow_script=$base/xsdpo.sh
    if [[ -f $CHECKPOINT_DIR/settings.env ]]; then
        worker_script=$CHECKPOINT_DIR/worker.slurm
        follow_script=$CHECKPOINT_DIR/submit.sh
        [[ -s $worker_script && -s $follow_script ]] || fail "Missing saved Slurm scripts"
    fi
    local job follow marker=$CHECKPOINT_DIR/latest_checkpointed_iteration.txt
    export RESUME_STEP=0
    export RESUME_MODE=disable
    if [[ -s $marker ]]; then
        RESUME_STEP=$(<"$marker")
        [[ $RESUME_STEP =~ ^[0-9]+$ ]] && (( RESUME_STEP < final_step )) || fail "Invalid or completed checkpoint: $marker"
        export VALIDATE_FIRST=False
        export RESUME_MODE=auto
    fi
    job=$(sbatch --parsable --partition=hitz-exclusive --account=hitz-exclusive --time=10-00:00:00 "${resources[@]}" --job-name="xs-${MODEL_PATH##*/}" "$worker_script")
    job=${job%%;*}
    echo "$EXPERIMENT training job $job"
    follow=$("${submit[@]}" --dependency="afterany:$job" --time=02:00:00 \
        --mem=180G --cpus-per-task=8 --job-name=xs-follow --output=.slurm/%x-%j.log \
        "$follow_script" --after "$job")
    echo "Follow-up job $follow"
    printf '%s %s %s\n' "$job" "$follow" "$RESUME_STEP" >> "$CHECKPOINT_DIR/jobs.log"
}

if [[ -z ${previous:-} ]]; then
    if [[ $TRAIN_MODE == lora ]]; then
        if (( ! $# )); then set -- google/gemma-4-12B-it; fi
        (( $# == 1 )) || fail "Specify one LoRA model per launch"
        case $1 in
            google/gemma-4-12B-it|google/gemma-4-E4B-it|allenai/Olmo-3-7B-Instruct) ;;
            *) fail "Unsupported LoRA model: $1" ;;
        esac
    else
        if (( ! $# )); then set -- google/gemma-4-12B-it allenai/Olmo-3-7B-Instruct; fi
        if [[ -n ${TASKS:-} ]]; then
            IFS=, read -ra EVAL_TASKS <<< "$TASKS"
        else
            source "${EVAL_TASKS_FILE:-$base/eval/eval_tasks.sh}"
        fi
        (( ${#EVAL_TASKS[@]} > 0 )) || fail "No evaluation tasks"
    fi
    for model in "$@"; do
        [[ $model =~ ^[a-zA-Z0-9_][a-zA-Z0-9_.-]*/[a-zA-Z0-9_][a-zA-Z0-9_.-]*$ ]] || fail "Expected owner/model"
    done
    for MODEL_PATH in "$@"; do
        export MODEL_PATH
        export EXPERIMENT="XSDPO-${MODEL_PATH//\//--}-${MAX_TRAIN_GROUPS}x6-lr$LEARNING_RATE-$RUN_ID"
        if [[ $TRAIN_MODE == lora ]]; then
            tag=${MODEL_PATH##*/}
            tag=${tag/gemma-4-/gemma4-}
            if [[ $SDPO_GPUS_PER_NODE != 8 ]]; then tag+="-${SDPO_GPUS_PER_NODE}gpu"; fi
            export EXPERIMENT="XSDPO-$tag-lora$LORA_RANK-${MAX_TRAIN_GROUPS}x6-n$ROLLOUTS_PER_PROMPT-lr$LEARNING_RATE-$RUN_ID"
        fi
        export CHECKPOINT_DIR="$PWD/checkpoints/$EXPERIMENT"
        export DATA_DIR="$CHECKPOINT_DIR/data" ROLLOUT_DATA_DIR="$CHECKPOINT_DIR/rollouts"
        if (( dry_run )); then echo "$EXPERIMENT"; settings; continue; fi
        [[ -s $SDPO_CONTAINER_IMAGE && -x $SDPO_CONTAINER_ENV/bin/python ]] || fail "Missing training runtime"
        mkdir -p .slurm "$CHECKPOINT_DIR"
        config=$CHECKPOINT_DIR/settings.env
        if [[ -f $config ]]; then
            settings | diff -u "$config" - || fail "Settings differ. Choose a new RUN_ID."
        else
            git rev-parse HEAD > "$CHECKPOINT_DIR/git-revision.txt"
            git status --short -- verl scripts data/prepare_macereason_math.py > "$CHECKPOINT_DIR/git-status.txt"
            cp "$(dirname "$0")/train_$TRAIN_MODE.sh" "$CHECKPOINT_DIR/launcher.sh"
            cp "$worker" "$CHECKPOINT_DIR/worker.slurm"
            cp "$0" "$CHECKPOINT_DIR/submit.sh"
            settings > "$config"
        fi
        if [[ $TRAIN_MODE == full ]]; then
            [[ -d .slurm/xsdpo-transformers/transformers/models/gemma4_unified ]] || fail "Missing evaluation runtime"
            export EVAL_TASKS_FILE=$CHECKPOINT_DIR/eval-tasks.sh
            if [[ ! -s $EVAL_TASKS_FILE ]]; then declare -p EVAL_TASKS > "$EVAL_TASKS_FILE"; fi
        fi
        train
    done
    exit 0
fi

# Accounting can lag the afterany dependency.
for attempt in {1..30}; do
    state=$(sacct -Xnj "$previous" -P -o State | head -1) || state=
    case "$state" in
        ''|RUNNING|COMPLETING|PENDING) sleep 10 ;;
        *) break ;;
    esac
done
step=0
marker=$CHECKPOINT_DIR/latest_checkpointed_iteration.txt
if [[ -s $marker ]]; then step=$(cat "$marker"); fi
echo "$previous state=$state step=$step"
if [[ $state == TIMEOUT && $step != "$final_step" ]]; then
    if [[ $step -le ${RESUME_STEP:-0} ]]; then
        echo "No checkpoint progress during allocation, stopping retries" >&2
        exit 1
    fi
    export RESUME_STEP=$step
    train
    exit 0
fi
[[ $state == COMPLETED || $state == TIMEOUT ]] || exit 1
[[ $step == "$final_step" ]] || { echo "Expected final checkpoint $final_step" >&2; exit 1; }

# The full-parameter export/evaluation pipeline cannot consume a PEFT checkpoint.
if [[ $TRAIN_MODE == lora ]]; then
    exit 0
fi
export MODEL="$CHECKPOINT_DIR/$EXPERIMENT"
module load Apptainer/1.4.5
if [[ ! -d $MODEL ]]; then
    staging=$(mktemp -d "$CHECKPOINT_DIR/merge.XXXXXX")
    apptainer exec --bind /scratch --env "PYTHONPATH=$runtime/otel-prometheus-0.61b0:$PWD" \
        "$SDPO_CONTAINER_IMAGE" "$SDPO_CONTAINER_ENV/bin/python" -m verl.model_merger merge \
        --backend fsdp --local_dir "$CHECKPOINT_DIR/global_step_$step/actor" --target_dir "$staging"
    [[ -s $staging/config.json ]] && compgen -G "$staging/*.safetensors" >/dev/null || exit 1
    mv -T "$staging" "$MODEL"
fi
source "$EVAL_TASKS_FILE"
export PYTHONPATH="$PWD/.slurm/xsdpo-transformers${PYTHONPATH:+:$PYTHONPATH}"
sbatch --parsable --partition=hitz-exclusive --account=hitz-exclusive --mem=96G \
    --array="0-$((${#EVAL_TASKS[@]} - 1))%4" "$base/eval/run_eval_task_model.sh"

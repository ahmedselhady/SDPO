#!/bin/bash
#SBATCH --job-name=mace-en-es-10-sdpo
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:2
#SBATCH --mem=100gb
#SBATCH --time=1-00:00:00
#SBATCH --output=/scratch/asalem/repos/SDPO/.slurm/%x-%j.out
#SBATCH --error=/scratch/asalem/repos/SDPO/.slurm/%x-%j.err

set -euo pipefail

NOTIFY="${NOTIFY:-$HOME/bin/slack_notify.py}"
MODEL_PATH="${MODEL_PATH:-nvidia/Nemotron-Research-Reasoning-Qwen-1.5B}"
model_name="${MODEL_PATH%/}"
model_name="${model_name##*/}"
TAG="$SLURM_JOB_NAME (#$SLURM_JOB_ID) [$model_name] on $(hostname)"
printf 'Starting %s\n' "$TAG"
# Fires on scancel or time limit (Slurm sends SIGTERM first)
trap '"$NOTIFY" "⚠️ $TAG was terminated (cancelled or hit time limit)" || true; exit 143' TERM

notify_failure() {
    local rc=$?
    trap - ERR
    printf 'ERROR: %s failed with exit code %s\n' "$TAG" "$rc" >&2
    if ! "$NOTIFY" "❌ $TAG failed with exit code $rc"; then
        printf '%s\n' 'Failed to send failure notification' >&2
    fi
    exit "$rc"
}
trap notify_failure ERR

fail() {
    printf '%s\n' "$1" >&2
    "$NOTIFY" "$1" || true
    exit 1
}

ROOT_DIR="/scratch/asalem/repos"
SDPO_DIR="${SDPO_DIR:-$ROOT_DIR/SDPO}"
SOURCE_DATASET="${SOURCE_DATASET:-ahmedselhady/mAceReason-Math}"
ENV_DIR="${SDPO_ENV:-/scratch/asalem/SDPO-venv}"
TEACHER_PROMPT_TOKENS=10752
# Use vanilla policy loss with GRPO advantages for the paired baseline.
POLICY_LOSS_MODE="${POLICY_LOSS_MODE:-sdpo}"
case "$POLICY_LOSS_MODE" in
    sdpo)
        training_method=SDPO
        experiment_prefix=""
        experiment_suffix="-full-ref${TEACHER_PROMPT_TOKENS}"
        dataset_suffix="${experiment_suffix}-gs"
        GRPO_ON_SUCCESS="${GRPO_ON_SUCCESS:-True}"
        ;;
    vanilla)
        training_method=GRPO
        experiment_prefix="GRPO-"
        experiment_suffix=""
        dataset_suffix="-grpo"
        GRPO_ON_SUCCESS=False
        ;;
    *) fail "POLICY_LOSS_MODE must be sdpo or vanilla." ;;
esac
case "${GRPO_ON_SUCCESS,,}" in
    true) grpo_success_tag="-gs" ;;
    false) grpo_success_tag="" ;;
    *) fail "GRPO_ON_SUCCESS must be True or False." ;;
esac
DATA_DIR="${DATA_DIR:-$SDPO_DIR/datasets/mAceReason-Math-en-es-10$dataset_suffix}"
source "$SDPO_DIR/scripts/macereason_training.sh"
model_tag="$(macereason_model_tag "$MODEL_PATH")"
EXPERIMENT="${EXPERIMENT:-${experiment_prefix}macereason-math-en-es-10-${model_tag}$experiment_suffix}${grpo_success_tag}"
CACHE_DIR="${CACHE_DIR:-/scratch/asalem/.cache/huggingface}"
CHECKPOINT_DIR="${CHECKPOINT_DIR:-$SDPO_DIR/checkpoints/$EXPERIMENT}"

ENV_FILE="$SDPO_DIR/.env"
if [[ ! -f "$ENV_FILE" ]]; then
    fail "ERROR: .env not found at $ENV_FILE; set HF_TOKEN in this file."
fi
set -a
source "$ENV_FILE"
set +a
if [[ -z "${HF_TOKEN:-}" ]]; then
    fail "ERROR: HF_TOKEN is not set in $ENV_FILE"
fi

export USER="${USER:-$(id -un)}"
export TASK="mAceReason-Math-en-es-10"
export EXPERIMENT
export RAY_ENABLE_UV_RUN_RUNTIME_ENV=0
export HF_HOME="$CACHE_DIR"
export HF_DATASETS_CACHE="$HF_HOME/datasets"
export VLLM_USE_V1=1
export PYTHONUNBUFFERED=1
set_macereason_compile_caches || exit 1
RAY_NUM_CPUS="${SLURM_CPUS_PER_TASK:-8}"
RAY_OBJECT_STORE_MEMORY=$((20 * 1024 * 1024 * 1024))
# Run loading in the trainer process by default to avoid worker teardown errors.
DATALOADER_NUM_WORKERS="${DATALOADER_NUM_WORKERS:-0}"

if [[ ! -f "$ENV_DIR/bin/activate" ]]; then
    fail "ERROR: SDPO environment not found at $ENV_DIR. See the setup instructions in SDPO/README.md."
fi

module load CUDA/12.8.0
source "$ENV_DIR/bin/activate"
SDPO_PYTHON="$ENV_DIR/bin/python"
if [[ ! -x "$SDPO_PYTHON" ]] || ! "$SDPO_PYTHON" --version >/dev/null; then
    if [[ -L "$SDPO_PYTHON" ]]; then
        printf 'Python symlink target: %s\n' "$(readlink "$SDPO_PYTHON")" >&2
    fi
    fail "ERROR: $SDPO_PYTHON cannot run on $(hostname). Set SDPO_ENV to an environment with a compute-node Python."
fi
# The CUDA job may inherit ROCr's device mask from the cluster environment.
# verl/Ray rejects it when CUDA_VISIBLE_DEVICES is also set.
unset ROCR_VISIBLE_DEVICES
# Triton compiles a CUDA helper on first use. The Zen3 assembler crashes
# on hyperion-256, where the system GCC and binutils build the helper.
if [[ ! -x /usr/bin/gcc || ! -x /usr/bin/as || ! -x /usr/bin/ld ]]; then
    fail "ERROR: System GCC/binutils required by Triton are unavailable."
fi
export CC=/usr/bin/gcc
export PATH="$ENV_DIR/bin:/usr/bin:/bin:$PATH"
ulimit -c 0

cd "$SDPO_DIR"
mkdir -p "$DATA_DIR" "$CHECKPOINT_DIR" "$HF_HOME" "$HF_DATASETS_CACHE"

"$NOTIFY" "Preparing dataset: source=$SOURCE_DATASET output=$DATA_DIR languages=en,es max_train_groups=10 seed=42" || true

"$SDPO_PYTHON" data/prepare_macereason_math.py \
    --dataset "$SOURCE_DATASET" \
    --output-dir "$DATA_DIR" \
    --languages en,es \
    --max-train-groups 10 \
    --seed 42
"$NOTIFY" "Dataset preparation complete" || true

"$NOTIFY" "🚀 $TAG Starting $training_method English/Spanish training (10 steps)" || true
"$NOTIFY" "🚀 $TAG Model: $MODEL_PATH" || true
"$NOTIFY" "🚀 $TAG Data: $DATA_DIR" || true
"$NOTIFY" "🚀 $TAG Experiment: $EXPERIMENT" || true
"$NOTIFY" "🚀 $TAG Checkpoint directory: $CHECKPOINT_DIR" || true

"$NOTIFY" "Launching verl.trainer.main_ppo; live training progress follows" || true
"$NOTIFY" "Ray resources: cpus=$RAY_NUM_CPUS object_store_memory=${RAY_OBJECT_STORE_MEMORY}B" || true
"$SDPO_PYTHON" -m verl.trainer.main_ppo --config-name sdpo \
    "algorithm.norm_adv_by_std_in_grpo=False" \
    "vars.dir=$SDPO_DIR" \
    "vars.task=$TASK" \
    "data.train_files=[$DATA_DIR/train.parquet]" \
    "data.val_files=[$DATA_DIR/test.parquet]" \
    "data.train_batch_size=2" \
    "data.dataloader_num_workers=$DATALOADER_NUM_WORKERS" \
    "data.parallel_group_batching.enabled=True" \
    "data.parallel_group_batching.group_key=parallel_id" \
    "actor_rollout_ref.model.path=$MODEL_PATH" \
    "+actor_rollout_ref.model.override_config.attn_implementation=sdpa" \
    "actor_rollout_ref.model.use_remove_padding=False" \
    "actor_rollout_ref.rollout.n=8" \
    "actor_rollout_ref.actor.fsdp_config.optimizer_offload=True" \
    "actor_rollout_ref.actor.ppo_mini_batch_size=2" \
    "actor_rollout_ref.actor.policy_loss.loss_mode=$POLICY_LOSS_MODE" \
    "actor_rollout_ref.actor.self_distillation.remove_thinking_from_demonstration=False" \
    "actor_rollout_ref.actor.self_distillation.grpo_on_success=$GRPO_ON_SUCCESS" \
    "actor_rollout_ref.actor.self_distillation.max_reprompt_len=$TEACHER_PROMPT_TOKENS" \
    "actor_rollout_ref.actor.self_distillation.solution_reference_language=en_only" \
    "actor_rollout_ref.actor.self_distillation.log_teacher_prompts=${LOG_TEACHER_PROMPTS:-3}" \
    "trainer.project_name=SDPO-multilingual" \
    "trainer.group_name=macereason-math-en-es" \
    "trainer.experiment_name=$EXPERIMENT" \
    "trainer.nnodes=1" \
    "trainer.n_gpus_per_node=2" \
    "trainer.total_epochs=1" \
    "trainer.total_training_steps=10" \
    "trainer.save_freq=25" \
    "trainer.test_freq=25" \
    "trainer.val_before_train=True" \
    "trainer.resume_mode=disable" \
    "trainer.default_local_dir=$CHECKPOINT_DIR" \
    "trainer.max_actor_ckpt_to_keep=2" \
    "ray_kwargs.ray_init.num_cpus=$RAY_NUM_CPUS" \
    "+ray_kwargs.ray_init.object_store_memory=$RAY_OBJECT_STORE_MEMORY"

"$NOTIFY" "✅ $TAG finished successfully" || true

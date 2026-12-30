#!/usr/bin/env bash
# Launch with bash, not sbatch. The same file runs the worker and timeout handler.
set -euo pipefail

fail() { echo "$*" >&2; exit 1; }
notify() { "$NOTIFY" "$@" || echo "Notifier failed: $*" >&2; }
export NOTIFY="$HOME/bin/slack_notify.py"
if [[ ${1:-} == --peer ]]; then
    case ${2:-} in
        peer7) queue=(--partition=hitz-exclusive --account=hitz-exclusive --time=10-00:00:00); languages=7 ;;
        peer_en) queue=(--partition=general --account=hitz --qos=gpu-regular --time=1-00:00:00); languages=1 ;;
        *) fail "Unknown peer configuration" ;;
    esac
    profile=$2
    if [[ ${3:-} == worker ]]; then
        : "${SDPO_DIR:?Missing submission directory}"
    else
        SDPO_DIR=$(cd "$(dirname "$0")/../../.." && pwd -P)
        export SDPO_DIR
    fi
    cd "$SDPO_DIR"
    export PROBE="$SDPO_DIR/scripts/hyperion/train/$profile" DATA_DIR="$SDPO_DIR/datasets/e4b-$profile"
    test -x "$NOTIFY" || fail "Missing job notifier"
    (cd "$DATA_DIR" && sha256sum --check data.sha256)
    case ${3:-submit} in
        submit|--dry-run)
            mkdir -p .slurm
            args=(--parsable "${queue[@]}" --gres=gpu:8 --cpus-per-task=32 --mem=768G
                --job-name="xs-$profile" --output="$SDPO_DIR/.slurm/%x-%j.out" --error="$SDPO_DIR/.slurm/%x-%j.err"
                "$SDPO_DIR/scripts/hyperion/train/xsdpo.sh" --peer "$profile" worker)
            if [[ ${3:-} == --dry-run ]]; then printf '%q ' sbatch "${args[@]}"; echo; exit 0; fi
            job=$(sbatch "${args[@]}")
            echo "$job"
            notify "Submitted E4B XSDPO $profile job $job"
            exit 0 ;;
        worker) : "${SLURM_JOB_ID:?}" ;;
        *) fail "Expected submit or --dry-run" ;;
    esac
    set -a
    source "$PROBE/settings.env"
    set +a
    export EXPERIMENT="XSDPO-E4B-rope-$profile-full-7500x$languages-n4-$SLURM_JOB_ID"
    export CHECKPOINT_DIR="$SDPO_DIR/checkpoints/$EXPERIMENT" GEMMA_LORA=0 LOCAL_ONLY=1 RESUME_MODE=disable
    export PYTHONPATH="$PROBE:$SDPO_DIR${PYTHONPATH:+:$PYTHONPATH}" RAY_DEDUP_LOGS=0
    unset SDPO_ENV
    mkdir -p "$CHECKPOINT_DIR"
    cp "$PROBE/settings.env" "$CHECKPOINT_DIR/"
    exec bash "$PROBE/phase.sh"
fi
mode=submit
case ${1:-} in
    --worker|--after)
        mode=${1#--}
        shift
        : "${SLURM_JOB_ID:?}" "${SDPO_DIR:?}" "${CHECKPOINT_DIR:?}"
        ;;
    *)
        export SDPO_DIR="$(cd "$(dirname "$0")/../../.." && pwd -P)"
        if [[ ${1:-} == --dry-run ]]; then mode=preview; shift; fi
        ;;
esac
cd "$SDPO_DIR"
model=${1:-}
case "$model" in
    OLMO|Olmo|olmo|OLMo|allenai/Olmo-3-7B-Instruct) model=OLMo; MODEL_PATH=allenai/Olmo-3-7B-Instruct ;;
    E4B|12B|E4B-full|12B-16gpu|12B-lora) MODEL_PATH=google/gemma-4-${model%%-*}-it ;;
    *) fail "Usage: $0 [--dry-run] E4B|12B|OLMo|E4B-full|12B-16gpu|12B-lora" ;;
esac
case "$model" in
    E4B|E4B-full|OLMo) NNODES=1; partition=hitz-exclusive; account=hitz-exclusive; wall=10-00:00:00 ;;
    12B-16gpu) NNODES=2; partition=general; account=hitz; wall=1-00:00:00 ;;
    12B|12B-lora) NNODES=4; partition=general; account=hitz; wall=1-00:00:00 ;;
esac
if [[ $mode == after ]]; then
    [[ $# == 3 && $2 =~ ^[0-9]+$ && $3 =~ ^[0-9]+$ ]] || fail "Invalid continuation"
else
    [[ $# == 1 ]] || fail "Expected one model"
fi

# The original model aliases retain the peer-distillation presets.
TRAIN_MODE=full
MAX_TRAIN_GROUPS=1000
TOTAL_EPOCHS=3
LORA_RANK=0
variant=full-peer2
extra_args=()
TRAIN_BATCH_SIZE=$((64 * 4))
TRAIN_GROUPS_PER_BATCH=43
ROLLOUTS_PER_PROMPT=8
MAX_RESPONSE_TOKENS=4096
LEARNING_RATE=1e-6
TOTAL_STEPS=50
SAVE_FREQ=10
TEST_FREQ=10
GPUS_PER_NODE=8

KL_LOSS_COEF=0.001
TEACHER_PROMPT_TOKENS=10752
TEACHER_SYNC_STEPS=2
case "$model" in
    12B-16gpu)
        TRAIN_BATCH_SIZE=64
        TRAIN_GROUPS_PER_BATCH=$(((TRAIN_BATCH_SIZE + 5) / 6))
        # Preserve the original 50 updates of 256 prompts.
        TOTAL_STEPS=$(((50 * 256 + TRAIN_BATCH_SIZE - 1) / TRAIN_BATCH_SIZE))
        ENABLE_ACTIVATION_OFFLOAD=False
        ;;
    E4B-full)
        LEARNING_RATE=3e-6
        TEST_FREQ=25
        variant=frozen
        TEACHER_SYNC_STEPS=0
        ;;
    12B-lora)
        NNODES=2
        TRAIN_MODE=lora
        LORA_RANK=32
        variant=rank32
        TRAIN_GROUPS_PER_BATCH=4
        TRAIN_BATCH_SIZE=$((TRAIN_GROUPS_PER_BATCH * 6))
        MAX_TRAIN_GROUPS=2000
        TOTAL_EPOCHS=2
        TOTAL_STEPS=$((TOTAL_EPOCHS * MAX_TRAIN_GROUPS / TRAIN_GROUPS_PER_BATCH))
        ROLLOUTS_PER_PROMPT=16
        TEST_FREQ=50
        LEARNING_RATE=1e-5
        TEACHER_SYNC_STEPS=0
        extra_args=(+actor_rollout_ref.model.merge_lora_for_rollout=True
            actor_rollout_ref.model.lora_alpha=64
            'actor_rollout_ref.model.target_modules=[q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj]')
        ;;
esac
if (( TEACHER_SYNC_STEPS == 0 )); then
    extra_args+=(actor_rollout_ref.actor.self_distillation.teacher_update_rate=0.0)
fi
TOTAL_GPUS=$((NNODES * GPUS_PER_NODE))
CONTAINER_IMAGE=${SDPO_CONTAINER_IMAGE:-$SDPO_DIR/runtime/gemma4-12b-runtime/vllm-v0.23.0.sif}
CONTAINER_ENV=${SDPO_CONTAINER_ENV:-$SDPO_DIR/runtime/container-venv}
source_data=$SDPO_DIR/datasets/xsdpo-macereason-${MAX_TRAIN_GROUPS}x6-seed42
export PYTHONPATH="$SDPO_DIR${PYTHONPATH:+:$PYTHONPATH}" RAY_DEDUP_LOGS=0
unset SDPO_ENV
logs=("--output=$SDPO_DIR/.slurm/%x-%j.out" "--error=$SDPO_DIR/.slurm/%x-%j.err")
resources=(--partition="$partition" --account="$account" --time="$wall" --nodes="$NNODES"
    --ntasks="$NNODES" --ntasks-per-node=1 --gres=gpu:8 --mem=768G --cpus-per-task=32)
if [[ $partition == general ]]; then
    resources+=(--constraint=a100 --qos=gpu-regular)
fi

settings() {
    local key
    for key in MODEL_PATH TRAIN_MODE LORA_RANK TOTAL_EPOCHS MAX_TRAIN_GROUPS NNODES TOTAL_GPUS TRAIN_BATCH_SIZE TRAIN_GROUPS_PER_BATCH ROLLOUTS_PER_PROMPT \
        MAX_RESPONSE_TOKENS LEARNING_RATE TOTAL_STEPS SAVE_FREQ TEST_FREQ KL_LOSS_COEF TEACHER_SYNC_STEPS; do
        printf '%s=%q\n' "$key" "${!key}"
    done
    echo GRPO_ON_SUCCESS=False
}

if [[ $mode == preview ]]; then
    settings
    echo "sbatch ${resources[*]} ${logs[*]} --job-name=xs-$model"
    exit
fi
test -x "$NOTIFY" || fail "Missing executable $NOTIFY"
test -r "$SDPO_DIR/verl/trainer/ppo/peer_distillation.py" || fail "Missing peer distillation code"

submit_training() {
    local start=$1 job follow=none
    job=$(sbatch --parsable "${resources[@]}" "${logs[@]}" --job-name="xs-$model" \
        "$SDPO_DIR/scripts/hyperion/train/xsdpo.sh" --worker "$model")
    job=${job%%;*}
    echo "Submitted $EXPERIMENT as $job at step $start"
    notify "Submitted $EXPERIMENT training $job at step $start"
    if [[ $partition == general ]]; then
        follow=$(sbatch --parsable --partition=general --account=hitz --time=02:00:00 \
            --mem=180G --cpus-per-task=8 --job-name=xs-12B-follow "${logs[@]}" \
            --dependency="afterany:$job" "$SDPO_DIR/scripts/hyperion/train/xsdpo.sh" --after "$model" "$job" "$start") \
            || { notify "Failed to schedule continuation for $job"; exit 1; }
        follow=${follow%%;*}
        echo "Continuation $follow"
        notify "Scheduled $EXPERIMENT follow-up $follow for $job"
    fi
    printf '%s\t%s\t%s\n' "$job" "$follow" "$start" >> "$CHECKPOINT_DIR/jobs.tsv"
}

if [[ $mode == submit ]]; then
    [[ -s $source_data/train.parquet && -s $source_data/test.parquet ]] || fail "Prepare data per scripts/hyperion/TRAINING.md"
    run=${RUN_ID:-$(date +%Y%m%d-%H%M%S)}
    [[ $run =~ ^[a-zA-Z0-9_-]+$ ]] || fail "Invalid RUN_ID"
    export EXPERIMENT=XSDPO-$model-$variant-lr$LEARNING_RATE-$run
    export CHECKPOINT_DIR=$SDPO_DIR/checkpoints/$EXPERIMENT
    mkdir -p .slurm checkpoints
    mkdir "$CHECKPOINT_DIR" || fail "Choose a fresh RUN_ID"
    (cd "$source_data" && sha256sum --check data.sha256)
    cp "$source_data/data.sha256" "$CHECKPOINT_DIR/"
    settings > "$CHECKPOINT_DIR/settings.env"
    submit_training 0
    exit
fi

marker=$CHECKPOINT_DIR/latest_checkpointed_iteration.txt
step=0
if [[ -s $marker ]]; then
    step=$(<"$marker")
    [[ $step =~ ^[0-9]+$ && -d $CHECKPOINT_DIR/global_step_$step/actor ]] || fail "Invalid checkpoint"
fi
if [[ $mode == after ]]; then
    for attempt in {1..30}; do
        state=$(sacct -Xnj "$2" -P -o State | head -1) || state=
        case "$state" in ''|RUNNING|COMPLETING|PENDING) sleep 10 ;; *) break ;; esac
    done
    notify "$EXPERIMENT job $2 ended with $state at checkpoint $step"
    if [[ $state == TIMEOUT ]] && (( step > $3 && step < TOTAL_STEPS )); then
        submit_training "$step"
    elif [[ $state != COMPLETED && $state != TIMEOUT ]] || (( step != TOTAL_STEPS )); then
        fail "No continuation for $2 ($state, step $step)"
    fi
    exit
fi

DATA_DIR=$source_data
(cd "$DATA_DIR" && sha256sum --check "$CHECKPOINT_DIR/data.sha256")
ROLLOUT_DATA_DIR=$CHECKPOINT_DIR/rollouts
RESUME_MODE=disable
VALIDATE_FIRST=True
if (( step > 0 )); then RESUME_MODE=auto; VALIDATE_FIRST=False; fi
on_exit() {
    local rc=$?
    if declare -F stop_sdpo_ray_cluster >/dev/null; then stop_sdpo_ray_cluster; fi
    notify "$EXPERIMENT training $SLURM_JOB_ID exited with status $rc"
}
trap on_exit EXIT
trap 'exit 143' TERM
notify "Starting $EXPERIMENT training $SLURM_JOB_ID on $TOTAL_GPUS GPUs at step $step"
(cd "$DATA_DIR" && sha256sum --check data.sha256)

source "$SDPO_DIR/scripts/macereason_training.sh"
CACHE_DIR=${HF_HOME:-/scratch/asalem/.cache/huggingface}
DATASET_TAG=${MAX_TRAIN_GROUPS}x6
TRAIN_SEED=42
POLICY_LOSS_MODE=sdpo
USE_KL_LOSS=True
GRPO_ON_SUCCESS=False
reference_language=en_only
SDPO_ALPHA=1.0
LOG_TEACHER_PROMPTS=3
KEEP_ACTOR=2
ROLLOUT_TP=1
TAG="$SLURM_JOB_NAME (#$SLURM_JOB_ID) [$MODEL_PATH] on $(hostname)"
ENV_FILE="$SDPO_DIR/.env"
if [[ ! -f "$ENV_FILE" ]]; then
    "$NOTIFY" "ERROR: .env not found at $ENV_FILE; set HF_TOKEN in this file." || true
    exit 1
fi
set -a
source "$ENV_FILE"
set +a
if [[ -z "${HF_TOKEN:-}" ]]; then
    "$NOTIFY" "ERROR: HF_TOKEN is not set in $ENV_FILE" || true
    exit 1
fi

export USER="${USER:-$(id -un)}"
export TASK="mAceReason-Math-${DATASET_TAG}"
export EXPERIMENT
export RAY_ENABLE_UV_RUN_RUNTIME_ENV=0
export HF_HOME="$CACHE_DIR"
export HF_DATASETS_CACHE="$HF_HOME/datasets"
export VLLM_USE_V1=1
export PYTHONUNBUFFERED=1
set_macereason_compile_caches || exit 1
if [[ "$MODEL_PATH" == google/gemma-4-* ]]; then
    # Independent rollout workers can collide in vLLM's shared AOT Inductor cache.
    export VLLM_CACHE_ROOT="${TORCHINDUCTOR_CACHE_DIR%/*}/vllm"
    export VLLM_USE_AOT_COMPILE=0
    export APPTAINERENV_VLLM_CACHE_ROOT="$VLLM_CACHE_ROOT"
    export APPTAINERENV_VLLM_USE_AOT_COMPILE="$VLLM_USE_AOT_COMPILE"
    echo "Gemma vLLM cache: $VLLM_CACHE_ROOT (AOT disabled)"
fi
# Ray needs 24 CPUs for the eight GPU workers, plus CPUs for the trainer.
RAY_NUM_CPUS="${SLURM_CPUS_PER_TASK:-32}"
RAY_OBJECT_STORE_MEMORY=$((40 * 1024 * 1024 * 1024))
DATALOADER_NUM_WORKERS="${DATALOADER_NUM_WORKERS:-0}"

# The CUDA job may inherit ROCr's device mask from the cluster environment.
# verl/Ray rejects it when CUDA_VISIBLE_DEVICES is also set.
unset ROCR_VISIBLE_DEVICES
if [[ ! -r "$CONTAINER_IMAGE" || ! -f "$CONTAINER_ENV/pyvenv.cfg" ]]; then
    printf 'ERROR: The container runtime requires %s and the Python environment at %s.\n' "$CONTAINER_IMAGE" "$CONTAINER_ENV" >&2
    exit 1
fi
# Hyperion's host glibc is older than the vLLM wheel requires.
module load Apptainer/1.4.5
driver_version=$(nvidia-smi --id=0 --query-gpu=driver_version --format=csv,noheader)
cuda_compat_args=()
if (( ${driver_version%%.*} < 580 )); then
    cuda_compat_args=(--env LD_LIBRARY_PATH=/usr/local/cuda/compat:/.singularity.d/libs:/usr/local/nvidia/lib:/usr/local/nvidia/lib64)
fi
otel_args=()
if [[ "$CONTAINER_IMAGE" -ef "$SDPO_DIR/runtime/gemma4-12b-runtime/vllm-v0.23.0.sif" ]]; then
    # Use the exporter paired with the image's SDK ahead of the shared venv's exporter.
    otel_path="$SDPO_DIR/runtime/gemma4-12b-runtime/otel-prometheus-0.61b0"
    otel_args=(--env "PYTHONPATH=$otel_path${PYTHONPATH:+:$PYTHONPATH}")
fi
python_cmd=(
    apptainer exec --nv --bind /scratch --pwd "$SDPO_DIR" "${cuda_compat_args[@]}" "${otel_args[@]}"
    --env "XSDPO_WORKER_DIR=$SDPO_DIR"
    --env CUDA_HOME=/usr/local/cuda,CC=/usr/bin/gcc
    "$CONTAINER_IMAGE" "$CONTAINER_ENV/bin/python"
)

ulimit -c 0
cd "$SDPO_DIR"
mkdir -p "$HF_HOME" "$HF_DATASETS_CACHE"
validation_args=(
    "data.val_batch_size=256"
    "actor_rollout_ref.rollout.val_kwargs.n=1"
    "actor_rollout_ref.rollout.val_kwargs.do_sample=False"
    "trainer.validation_data_dir=$CHECKPOINT_DIR/validation"
    "+trainer.validation_by_language=True"
)
ray_steps=()
stop_sdpo_ray_cluster() {
    local step
    for step in "${ray_steps[@]}"; do
        kill "$step" 2>/dev/null || true
    done
    for step in "${ray_steps[@]}"; do
        wait "$step" 2>/dev/null || true
    done
    ray_steps=()
}

ray_init_overrides=(
    "ray_kwargs.ray_init.num_cpus=$RAY_NUM_CPUS"
    "+ray_kwargs.ray_init.object_store_memory=$RAY_OBJECT_STORE_MEMORY"
)
if (( NNODES > 1 )); then
    ray_head_ip=$("${python_cmd[@]}" -c 'from ray.util import get_node_ip_address; print(get_node_ip_address())')
    ray_port=$((20000 + SLURM_JOB_ID % 20000))
    ray_address="$ray_head_ip:$ray_port"
    export RAY_ADDRESS="$ray_address"
    ray_step=(srun --exact --overlap --nodes=1 --ntasks=1 --cpus-per-task="$RAY_NUM_CPUS" --gres="gpu:$GPUS_PER_NODE")
    ray_start=("${python_cmd[@]}" -m ray.scripts.scripts start --block
        --num-cpus="$RAY_NUM_CPUS" --num-gpus="$GPUS_PER_NODE" --object-store-memory="$RAY_OBJECT_STORE_MEMORY")
    "${ray_step[@]}" --nodelist="$SLURMD_NODENAME" "${ray_start[@]}" \
        --head --node-ip-address="$ray_head_ip" --port="$ray_port" --include-dashboard=false &
    ray_steps+=("$!")
    timeout 120 "${python_cmd[@]}" - "$ray_head_ip" "$ray_port" <<'PY'
import socket
import sys
import time

while True:
    try:
        with socket.create_connection((sys.argv[1], int(sys.argv[2])), timeout=1):
            break
    except OSError:
        time.sleep(1)
PY
    node_list=$(scontrol show hostnames "$SLURM_JOB_NODELIST")
    while IFS= read -r node; do
        [[ "$node" != "$SLURMD_NODENAME" ]] || continue
        "${ray_step[@]}" --nodelist="$node" bash -c '
            umask 077
            mkdir -p -- "$TRITON_CACHE_DIR" "$TORCHINDUCTOR_CACHE_DIR" || exit 1
            exec "$@"
        ' bash "${ray_start[@]}" --address="$ray_address" &
        ray_steps+=("$!")
    done <<< "$node_list"
    timeout 180 "${python_cmd[@]}" - "$ray_address" "$NNODES" "$GPUS_PER_NODE" <<'PY'
import sys
import time

import ray

ray.init(address=sys.argv[1])
nodes_expected, gpus_per_node = map(int, sys.argv[2:])
while True:
    gpu_nodes = [node for node in ray.nodes() if node["Alive"] and node["Resources"].get("GPU") == gpus_per_node]
    if len(gpu_nodes) == nodes_expected:
        print(f"Ray ready with {nodes_expected} nodes and {nodes_expected * gpus_per_node} GPUs", flush=True)
        break
    time.sleep(2)
ray.shutdown()
PY
    ray_init_overrides=("+ray_kwargs.ray_init.address=$ray_address")
fi

"$NOTIFY" "Launching verl.trainer.main_ppo; live training progress follows" || true
printf 'Training batch: %s groups, %s prompts, %s rollouts per prompt, %s response tokens, %s GPUs\n' \
    "$TRAIN_GROUPS_PER_BATCH" "$TRAIN_BATCH_SIZE" "$ROLLOUTS_PER_PROMPT" "$MAX_RESPONSE_TOKENS" "$TOTAL_GPUS"
printf 'Actor learning rate=%s reference KL enabled=%s coefficient=%s\n' "$LEARNING_RATE" "$USE_KL_LOSS" "$KL_LOSS_COEF"
echo "Training mode=$TRAIN_MODE peer sync interval=$TEACHER_SYNC_STEPS (0 means frozen)"
printf 'Training rollout dumps: %s\n' "$ROLLOUT_DATA_DIR"
"$NOTIFY" "Ray resources: cpus=$RAY_NUM_CPUS object_store_memory=${RAY_OBJECT_STORE_MEMORY}B" || true
training_status=0
"${python_cmd[@]}" -m verl.trainer.main_ppo --config-name sdpo \
    "algorithm.norm_adv_by_std_in_grpo=False" \
    "actor_rollout_ref.actor.policy_loss.loss_mode=$POLICY_LOSS_MODE" \
    "vars.dir=$SDPO_DIR" \
    "vars.task=$TASK" \
    "data.train_files=[$DATA_DIR/train.parquet]" \
    "data.val_files=[$DATA_DIR/test.parquet]" \
    "data.train_batch_size=$TRAIN_BATCH_SIZE" \
    "data.max_response_length=$MAX_RESPONSE_TOKENS" \
    "data.dataloader_num_workers=$DATALOADER_NUM_WORKERS" \
    "+data.parallel_group_batching.keep_english_on_trim=True" \
    "data.parallel_group_batching.enabled=True" \
    "data.parallel_group_batching.group_key=parallel_id" \
    "data.seed=$TRAIN_SEED" "actor_rollout_ref.actor.data_loader_seed=$TRAIN_SEED" \
    "actor_rollout_ref.model.path=$MODEL_PATH" \
    "actor_rollout_ref.model.lora_rank=$LORA_RANK" "${extra_args[@]}" \
    "+actor_rollout_ref.model.override_config.attn_implementation=sdpa" \
    "actor_rollout_ref.model.use_remove_padding=False" \
    "actor_rollout_ref.model.enable_activation_offload=${ENABLE_ACTIVATION_OFFLOAD:-False}" \
    "actor_rollout_ref.actor.fsdp_config.use_meta_init=False" \
    "actor_rollout_ref.ref.fsdp_config.use_meta_init=False" \
    "actor_rollout_ref.rollout.tensor_model_parallel_size=${ROLLOUT_TP:-1}" \
    "actor_rollout_ref.rollout.n=$ROLLOUTS_PER_PROMPT" \
    "actor_rollout_ref.actor.fsdp_config.optimizer_offload=True" \
    "actor_rollout_ref.actor.ppo_mini_batch_size=$TRAIN_BATCH_SIZE" \
    "actor_rollout_ref.actor.optim.lr=$LEARNING_RATE" \
    "actor_rollout_ref.actor.use_kl_loss=$USE_KL_LOSS" \
    "actor_rollout_ref.actor.kl_loss_coef=$KL_LOSS_COEF" \
    "actor_rollout_ref.actor.calculate_entropy=True" \
    "actor_rollout_ref.actor.entropy_coeff=0" \
    "actor_rollout_ref.actor.self_distillation.remove_thinking_from_demonstration=False" \
    "actor_rollout_ref.actor.self_distillation.reference_reasoning_only=False" \
    "actor_rollout_ref.actor.self_distillation.alpha=$SDPO_ALPHA" \
    "actor_rollout_ref.actor.self_distillation.distillation_topk=512" \
    "actor_rollout_ref.actor.self_distillation.distillation_add_tail=True" \
    "actor_rollout_ref.actor.self_distillation.grpo_on_success=$GRPO_ON_SUCCESS" \
    "actor_rollout_ref.actor.self_distillation.peer_sync_interval=$TEACHER_SYNC_STEPS" \
    "actor_rollout_ref.actor.self_distillation.max_reprompt_len=$TEACHER_PROMPT_TOKENS" \
    "actor_rollout_ref.actor.self_distillation.solution_reference_language=$reference_language" \
    "actor_rollout_ref.actor.self_distillation.log_teacher_prompts=$LOG_TEACHER_PROMPTS" \
    "trainer.project_name=SDPO-multilingual" \
    "trainer.group_name=macereason-math-$MAX_TRAIN_GROUPS" \
    "trainer.experiment_name=$EXPERIMENT" \
    "trainer.nnodes=$NNODES" \
    "trainer.n_gpus_per_node=$GPUS_PER_NODE" \
    "trainer.total_epochs=$TOTAL_EPOCHS" "trainer.total_training_steps=$TOTAL_STEPS" \
    "trainer.save_freq=${SAVE_FREQ:-10}" \
    "trainer.test_freq=${TEST_FREQ:-10}" "${validation_args[@]}" \
    "trainer.val_before_train=${VALIDATE_FIRST:-True}" \
    "trainer.resume_mode=${RESUME_MODE:-disable}" \
    "trainer.default_local_dir=$CHECKPOINT_DIR" \
    "trainer.rollout_data_dir=$ROLLOUT_DATA_DIR" \
    "trainer.max_actor_ckpt_to_keep=${KEEP_ACTOR:-null}" \
    "${ray_init_overrides[@]}" || training_status=$?
exit "$training_status"

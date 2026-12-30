#!/bin/bash
#SBATCH --job-name=sdpo-gemma4-e2b-probe
#SBATCH --partition=hitz-exclusive
#SBATCH --account=hitz-exclusive
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:2
#SBATCH --constraint=a100
#SBATCH --mem=200G
#SBATCH --time=00:40:00
#SBATCH --output=.slurm/%x-%j.log

set -euo pipefail

cd "${SLURM_SUBMIT_DIR:?}"
repo="$PWD"
model=google/gemma-4-E2B-it
data="$repo/datasets/mAceReason-Math-en-es-10"
image="${SDPO_CONTAINER_IMAGE:-/scratch/asalem/SDPO-qwen35-vllm-0.19.1.sif}"
venv="${SDPO_CONTAINER_ENV:-/scratch/asalem/SDPO-qwen35-container-venv}"
export TASK=mAceReason-Math-en-es-10
export EXPERIMENT="gemma4-e2b-probe-$SLURM_JOB_ID"
export HF_HOME="${CACHE_DIR:-/scratch/asalem/.cache/huggingface}"
export RAY_ENABLE_UV_RUN_RUNTIME_ENV=0 PYTHONUNBUFFERED=1
unset ROCR_VISIBLE_DEVICES
if [[ -f .env ]]; then
    set -a
    source .env
    set +a
fi
unset HF_HUB_OFFLINE
module load Apptainer/1.4.5
python_cmd=(apptainer exec --nv --bind /scratch
    --env CUDA_HOME=/usr/local/cuda,CC=/usr/bin/gcc "$image" "$venv/bin/python")

nvidia-smi --query-gpu=name,memory.total --format=csv
"${python_cmd[@]}" -c 'from importlib.metadata import version; from transformers import Gemma4Config; print("Transformers", version("transformers"), "vLLM", version("vllm"))'

"${python_cmd[@]}" -m verl.trainer.main_ppo --config-name sdpo \
    "vars.dir=$repo" \
    "data.train_files=[$data/train.parquet]" \
    "data.val_files=[$data/test.parquet]" \
    data.train_batch_size=2 data.dataloader_num_workers=0 \
    data.max_prompt_length=2048 data.max_response_length=512 max_model_len=4096 \
    "actor_rollout_ref.model.path=$model" \
    +actor_rollout_ref.model.override_config.attn_implementation=sdpa \
    actor_rollout_ref.model.use_remove_padding=False \
    actor_rollout_ref.actor.fsdp_config.use_meta_init=False \
    actor_rollout_ref.ref.fsdp_config.use_meta_init=False \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=True \
    actor_rollout_ref.actor.ppo_mini_batch_size=2 \
    actor_rollout_ref.actor.use_kl_loss=True \
    actor_rollout_ref.actor.self_distillation.max_reprompt_len=3584 \
    actor_rollout_ref.actor.self_distillation.distillation_topk=128 \
    actor_rollout_ref.rollout.n=2 actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
    actor_rollout_ref.rollout.agent.num_workers=2 \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.4 \
    trainer.n_gpus_per_node=2 trainer.total_epochs=1 trainer.total_training_steps=2 \
    trainer.save_freq=-1 trainer.test_freq=-1 trainer.resume_mode=disable \
    'trainer.logger=[console]' "trainer.default_local_dir=$repo/checkpoints/$EXPERIMENT" \
    "ray_kwargs.ray_init.num_cpus=$SLURM_CPUS_PER_TASK"

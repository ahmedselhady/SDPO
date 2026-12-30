#!/bin/bash
#SBATCH --job-name=sdpo-gemma12b-build
#SBATCH --output=.slurm/gemma4-12b-runtime/build-%j.log
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=02:00:00
set -euo pipefail

cd "$SLURM_SUBMIT_DIR"
runtime="$PWD/.slurm/gemma4-12b-runtime"
scratch=$(mktemp -d /tmp/sdpo-gemma12b.XXXXXXXX)
trap 'rm -rf -- "$scratch"' EXIT
export APPTAINER_TMPDIR="$scratch"
export APPTAINER_CACHEDIR="$scratch/cache"
module load Apptainer/1.4.5

image="$runtime/vllm-v0.23.0.sif"
if [[ ! -s "$image" ]]; then
    apptainer pull --mksquashfs-args "-comp gzip -processors $SLURM_CPUS_PER_TASK" \
        "$scratch/runtime.sif" docker://docker.io/vllm/vllm-openai:v0.23.0
    candidate="$scratch/runtime.sif"
else
    candidate="$image"
fi
apptainer exec --bind /scratch "$candidate" /scratch/asalem/SDPO-qwen35-container-venv/bin/python -u - <<'PY'
import torch
import transformers
import vllm
from transformers import AutoConfig, AutoModelForImageTextToText
from vllm import ModelRegistry

config = AutoConfig.for_model("gemma4_unified")
assert type(config) in AutoModelForImageTextToText._model_mapping
assert "Gemma4UnifiedForConditionalGeneration" in ModelRegistry.get_supported_archs()
import verl.trainer.main_ppo
import verl.workers.fsdp_workers
import verl.workers.rollout.vllm_rollout.vllm_async_server
print(f"Gemma 4 Unified preflight passed: torch {torch.__version__}, CUDA {torch.version.cuda}, transformers {transformers.__version__}, vLLM {vllm.__version__}")
PY
if [[ "$candidate" != "$image" ]]; then
    cp "$candidate" "$image.$SLURM_JOB_ID.part"
    mv "$image.$SLURM_JOB_ID.part" "$image"
fi

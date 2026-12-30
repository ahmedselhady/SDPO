#!/bin/bash
# Usage: scripts/hyperion/train_lora.sh [--dry-run] [owner/model]
set -euo pipefail

export TRAIN_MODE=lora SDPO_GPUS_PER_NODE=${SDPO_GPUS_PER_NODE:-8}
export GEMMA_LORA=1 LORA_RANK=32 LORA_ALPHA=64 LEARNING_RATE=${LEARNING_RATE:-1e-5}
export MAX_TRAIN_GROUPS=${MAX_TRAIN_GROUPS:-2000} ROLLOUTS_PER_PROMPT=${ROLLOUTS_PER_PROMPT:-16}
export TEST_FREQ=${TEST_FREQ:-50} VALIDATE_FIRST=True NOTIFY="${NOTIFY:-$HOME/bin/slack_notify.py}"

exec bash "$(dirname "$0")/xsdpo.sh" --submit "$@"

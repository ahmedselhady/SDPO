#!/bin/bash
# Usage: scripts/hyperion/train_full.sh [--dry-run] [owner/model ...]
set -euo pipefail

export TRAIN_MODE=full
export GEMMA_LORA=0 LORA_RANK=0 LORA_ALPHA=0 LEARNING_RATE=${LEARNING_RATE:-1e-6}
export MAX_TRAIN_GROUPS=${MAX_TRAIN_GROUPS:-500} ROLLOUTS_PER_PROMPT=${ROLLOUTS_PER_PROMPT:-8}
export TEST_FREQ=${TEST_FREQ:-10} VALIDATE_FIRST=False NOTIFY="${NOTIFY:-$HOME/bin/slack_notify.py}"

exec bash "$(dirname "$0")/xsdpo.sh" --submit "$@"

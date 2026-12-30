#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
export WORKDIR=$PWD NOTIFY="${NOTIFY:-$HOME/bin/slack_notify.py}" EVAL_PROCESSES=2
export EVAL_TASKS_FILE="$PWD/scripts/hyperion/eval/base_suite_tasks.sh"
source "$EVAL_TASKS_FILE"
export PYTHONPATH="$PWD/runtime/xsdpo-transformers${PYTHONPATH:+:$PYTHONPATH}"
export RESULTS_DIR="$PWD/eval_results/base_suite"
[[ -d runtime/xsdpo-transformers/transformers/models/gemma4_unified ]]
mkdir -p .slurm "$RESULTS_DIR"
if (( ! $# )); then
    set -- google/gemma-4-12B-it allenai/Olmo-3-7B-Instruct
fi
for MODEL in "$@"; do
    export MODEL
    echo "$MODEL: ${EVAL_TASKS[*]}"
    sbatch --parsable --partition=hitz-exclusive --account=hitz-exclusive \
        --job-name="base-${MODEL##*/}" --gres=gpu:2 --cpus-per-task=16 --mem=192G \
        --array="0-$((${#EVAL_TASKS[@]} - 1))%1" scripts/hyperion/eval/run_eval_task_model.sh
done

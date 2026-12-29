#!/usr/bin/env bash
# Simulate Slurm, Apptainer and notifications in an isolated copy.
set -euo pipefail
cd "$(dirname "$0")/../.."
tmp=$(mktemp -d)
trap 'rm -rf -- "$tmp"' EXIT
export HOME=$tmp PATH="$tmp/bin:$PATH" RUN_ID=test
mkdir -p "$tmp"/{bin,scripts/hyperion/train,verl/trainer/ppo,.slurm/gemma4-12b-runtime,datasets}
cp scripts/hyperion/train/xsdpo.sh "$tmp/scripts/hyperion/train/"
cp scripts/macereason_training.sh "$tmp/scripts/"
# No downloaded dataset or credentials are required.
fixture=$tmp/datasets/xsdpo-macereason-1000x6-seed42
mkdir "$fixture"
echo train > "$fixture/train.parquet"
echo test > "$fixture/test.parquet"
(cd "$fixture" && sha256sum train.parquet test.parquet > data.sha256)
cd "$tmp"
touch verl/trainer/ppo/peer_distillation.py .slurm/gemma4-12b-runtime/vllm-v0.23.0.sif pyvenv.cfg
echo HF_TOKEN=test > .env
launcher=scripts/hyperion/train/xsdpo.sh
export HF_HOME=$tmp/cache SDPO_CONTAINER_ENV=$tmp SDPO_CONTAINER_IMAGE=$tmp/.slurm/gemma4-12b-runtime/vllm-v0.23.0.sif
mock() { printf '#!/bin/bash\n%s\n' "$2" > "bin/$1"; chmod +x "bin/$1"; }
mock slack_notify.py 'echo "$*" >> "$HOME/notices"'
mock sbatch 'echo "$*" >> "$HOME/calls"; echo 123'
mock sacct 'echo TIMEOUT'
export BASH_ENV=$tmp/mock-env
printf 'unset -f module apptainer sbatch srun sacct scontrol nvidia-smi || true\nexport PATH="$HOME/bin:/usr/bin:/bin"\n' > "$BASH_ENV"
mock module 'exit 0'
mock nvidia-smi 'echo 580'
mock scontrol 'echo head'
mock srun 'exit 0'
mock apptainer 'echo "$*" >> "$HOME/commands"; echo 127.0.0.1'
export SDPO_DIR=$tmp SLURM_JOB_ID=123 SLURM_JOB_NODELIST=head SLURMD_NODENAME=head
for model in E4B OLMo 12B; do
    "$launcher" --dry-run "$model" | grep 'LEARNING_RATE=1e-6'
    "$launcher" "$model"
    export EXPERIMENT="XSDPO-$model-full-peer2-lr1e-6-test" SLURM_JOB_NAME="xs-$model"
    export CHECKPOINT_DIR=$tmp/checkpoints/$EXPERIMENT
    "$CHECKPOINT_DIR/xsdpo.sh" --worker "$model"
    grep -q "Submitted $EXPERIMENT" notices
    grep -q "Starting $EXPERIMENT" notices
done
"$launcher" --dry-run allenai/Olmo-3-7B-Instruct | grep '^MODEL_PATH=allenai/Olmo-3-7B-Instruct$'
grep -q 'actor_rollout_ref.model.path=allenai/Olmo-3-7B-Instruct .*trainer.nnodes=1 trainer.n_gpus_per_node=8' commands
grep -q 'job-name=xs-OLMo .*--worker OLMo' calls
mkdir -p "$CHECKPOINT_DIR/global_step_10/actor"
echo 10 > "$CHECKPOINT_DIR/latest_checkpointed_iteration.txt"
"$CHECKPOINT_DIR/xsdpo.sh" --after 12B 123 0
"$CHECKPOINT_DIR/xsdpo.sh" --worker 12B
grep -q 'trainer.resume_mode=auto' commands
grep -q 'trainer.val_before_train=False' commands
grep -q '123[[:space:]]123[[:space:]]10' "$CHECKPOINT_DIR/jobs.tsv"
grep -q 'partition=hitz-exclusive .*--nodes=1 ' calls
grep -q 'partition=general .*--nodes=4 ' calls
[[ $(grep -c 'dependency=afterany:123' calls) == 2 ]]
[[ $(wc -l < calls) == 6 ]]
[[ $(grep -c -- '--output=.*/.slurm/%x-%j.out --error=.*/.slurm/%x-%j.err' calls) == 6 ]]
[[ $(grep -c 'lora_rank=0 .*actor.optim.lr=1e-6 .*grpo_on_success=False' commands) == 4 ]]
[[ $(grep -c 'peer_sync_interval=2' commands) == 4 ]]
echo 'Training launcher checks passed'

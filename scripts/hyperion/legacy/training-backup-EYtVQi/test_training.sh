#!/bin/bash
# Exercise both launchers in a disposable checkout, with no cluster access.
set -euo pipefail
cd "$(dirname "$0")"
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
mkdir -p "$tmp"/{scripts/hyperion/{train,eval},bin,.slurm/gemma4-12b-runtime,.slurm/xsdpo-transformers/transformers/models/gemma4_unified}
cp train_{full,lora}.sh xsdpo.sh "$tmp/scripts/hyperion/"
cp train/train_sdpo_macereason_500_8gpu.slurm "$tmp/scripts/hyperion/train/"
cp eval/eval_tasks.sh "$tmp/scripts/hyperion/eval/"
cd "$tmp"
printf 'mock' > .slurm/gemma4-12b-runtime/vllm-v0.23.0.sif
ln -s /bin/true bin/python
sed -i "s@/scratch/asalem/SDPO-qwen35-container-venv@$tmp@" scripts/hyperion/xsdpo.sh
export PATH="$tmp/bin:$PATH" RUN_ID=test
cat > bin/sbatch <<'MOCK'
#!/bin/bash
echo "$TRAIN_MODE $VALIDATE_FIRST $RESUME_STEP $*" >> "$WORKDIR/calls"
echo 101
MOCK
printf '#!/bin/bash\necho TIMEOUT\n' > bin/sacct
printf '#!/bin/bash\necho mock-revision\n' > bin/git
chmod +x bin/sacct bin/sbatch bin/git
launcher=scripts/hyperion
"$launcher/train_full.sh" --dry-run > preview
[[ $(grep -c '^TOTAL_STEPS=125$' preview) == 2 ]]
"$launcher/train_lora.sh" --dry-run > preview
grep -qx TOTAL_STEPS=500 preview
[[ ! -e calls && ! -e checkpoints ]]
if MAX_TRAIN_GROUPS=501 "$launcher/train_full.sh" --dry-run 2>/dev/null; then exit 1; fi
"$launcher/train_lora.sh"
dir=$PWD/checkpoints/XSDPO-gemma4-12B-it-lora32-2000x6-n16-lr1e-5-test
grep -q '^lora True 0 .*worker.slurm' calls
grep -q 'afterany:101 .*submit.sh --after 101' calls
echo 10 > "$dir/latest_checkpointed_iteration.txt"
if TRAIN_SEED=99 "$launcher/train_lora.sh" >/dev/null 2>&1; then exit 1; fi
export WORKDIR=$PWD CHECKPOINT_DIR=$dir EXPERIMENT=${dir##*/} MODEL_PATH=google/gemma-4-12B-it GEMMA_LORA=1
set -a
source "$dir/settings.env"
set +a
bash "$dir/submit.sh" --after 101
grep -q '^lora False 10 .*worker.slurm' calls
if RESUME_STEP=10 bash "$dir/submit.sh" --after 101 2>/dev/null; then exit 1; fi
unset MAX_TRAIN_GROUPS ROLLOUTS_PER_PROMPT LEARNING_RATE TEST_FREQ
"$launcher/train_full.sh" google/gemma-4-12B-it
grep -q '^full False 0 .*worker.slurm' calls
[[ $(wc -l < calls) == 6 ]]
"$launcher/train_lora.sh" allenai/Olmo-3-7B-Instruct
grep -q '^lora True 0 .*--gres=gpu:8 .*Olmo-3-7B-Instruct' calls
SDPO_GPUS_PER_NODE=2 "$launcher/train_lora.sh" google/gemma-4-E4B-it
export CHECKPOINT_DIR=$PWD/checkpoints/XSDPO-gemma4-E4B-it-2gpu-lora32-2000x6-n16-lr1e-5-test
export EXPERIMENT=${CHECKPOINT_DIR##*/}
set -a
source "$CHECKPOINT_DIR/settings.env"
set +a
echo 20 > "$CHECKPOINT_DIR/latest_checkpointed_iteration.txt"
bash "$CHECKPOINT_DIR/submit.sh" --after 101
grep -q '^lora True 0 .*--gres=gpu:2 .*gemma-4-E4B-it' calls
grep -q '^lora False 20 .*--gres=gpu:2 .*gemma-4-E4B-it' calls
echo "Training launcher tests passed"

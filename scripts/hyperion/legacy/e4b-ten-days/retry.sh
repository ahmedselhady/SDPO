set -eu
for d in checkpoints/GRPO-*222707; do
(
read old follow step < "$d/jobs.log"
set -a
source "$d/settings.env"
RUN_ID=${d: -15}
GEMMA_LORA=1
NOTIFY=/bin/true
set +a
bash ".slurm/e4b-ten-days/grpo-retry.sh" --submit "$MODEL_PATH"
)
done

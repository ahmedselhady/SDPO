set -eu
for d in checkpoints/XSDPO-gemma4-E4B-it-2gpu-lora32-2000x6-n16-lr1e-5-20261225-224731 checkpoints/GRPO-*222707; do
(
read old follow step < "$d/jobs.log"
set -a
source "$d/settings.env"
RUN_ID=${d: -15}
GEMMA_LORA=1
NOTIFY=/bin/true
set +a
bash ".slurm/e4b-ten-days/$old.sh" --submit "$MODEL_PATH"
)
done

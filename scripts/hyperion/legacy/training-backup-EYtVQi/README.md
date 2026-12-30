# Training on Hyperion

Run these commands from the repository root. Training uses 8 A100 GPUs by default. LoRA also supports 2.

## Preview settings

These commands show the settings without submitting a job.

```bash
scripts/hyperion/train_lora.sh --dry-run
scripts/hyperion/train_full.sh --dry-run google/gemma-4-12B-it
```

## Start a run

Choose one command.

```bash
# Train Gemma with LoRA on 2,000 problems
RUN_ID=gemma-lora-01 scripts/hyperion/train_lora.sh

# Train OLMo with LoRA on 2,000 problems
scripts/hyperion/train_lora.sh allenai/Olmo-3-7B-Instruct

# Train Gemma E4B with LoRA on 2,000 problems using 2 GPUs
SDPO_GPUS_PER_NODE=2 scripts/hyperion/train_lora.sh google/gemma-4-E4B-it

# Train all Gemma parameters on 500 problems
RUN_ID=gemma-full-01 scripts/hyperion/train_full.sh google/gemma-4-12B-it

# Train all OLMo parameters on 500 problems
RUN_ID=olmo-full-01 scripts/hyperion/train_full.sh allenai/Olmo-3-7B-Instruct
```

**Omitting the model from `train_full.sh` submits both Gemma and OLMo jobs.**

## Check progress or resume

Run `squeue --me` to check your jobs. Logs are in `.slurm/` and saved progress is in `checkpoints/`.

To resume a stopped run, repeat its command with the same `RUN_ID` and settings. Use a new ID to start fresh.

See [Training settings](TRAINING.md) for more examples.

# Hyperion XSDPO training

Run from the repository root. Preview the settings without writing files or submitting jobs.

```bash
scripts/hyperion/train_lora.sh --dry-run
scripts/hyperion/train_full.sh --dry-run google/gemma-4-12B-it
```

Remove `--dry-run` to submit. **Without a model argument, full training submits two jobs**, one each for `google/gemma-4-12B-it` and `allenai/Olmo-3-7B-Instruct`. LoRA defaults to Gemma 4 12B. Pass `allenai/Olmo-3-7B-Instruct` or `google/gemma-4-E4B-it` to select another model.

| Default | LoRA | Full parameters |
| --- | --- | --- |
| Problems | 2,000 | 500 |
| Rollouts per prompt | 16 | 8 |
| Updates | 500 | 125 |
| Learning rate | 1e-5 | 1e-6 |
| Rank / alpha | 32 / 64 | N/A |
| Validation | Step 0, every 50 steps and final | Every 10 steps and final |
| After training | Keep local checkpoints | Merge and submit evaluation array |

Each run uses one node with eight A100s (two for LoRA with `SDPO_GPUS_PER_NODE=2`), one epoch, four problems per update, and six prompts per problem (bn, en, es, te, th, zh). Validation uses all 14 languages. Checkpoints are saved every ten updates and at completion. The worker keeps the latest two actor checkpoints.

## Run and resume

```bash
RUN_ID=gemma-lora-01 scripts/hyperion/train_lora.sh
RUN_ID=gemma-full-01 scripts/hyperion/train_full.sh google/gemma-4-12B-it
```

Override `MAX_TRAIN_GROUPS`, `ROLLOUTS_PER_PROMPT`, `TEST_FREQ`, `LEARNING_RATE`, or `TRAIN_SEED` in the environment. The default sampling and data loader seed is 42. Use a multiple of four problems. For example, preview a larger full run with the LoRA data and rollout counts.

```bash
MAX_TRAIN_GROUPS=2000 ROLLOUTS_PER_PROMPT=16 TEST_FREQ=50 \
  scripts/hyperion/train_full.sh --dry-run google/gemma-4-12B-it
```

The follow-up job resubmits after a 24-hour timeout if the checkpoint advanced. After a failure, repeat the original command with the same run ID and settings once the old jobs have stopped. Use a new ID for changed experiments. If omitted, the ID is a timestamp.

Each new experiment directory under `checkpoints/` contains the following records.

- `settings.env` records selected public settings. The launcher checks these before reusing a directory.
- `launcher.sh`, `submit.sh`, and `worker.slurm` capture the scripts. Slurm uses the saved submitter and worker for continuations.
- `git-revision.txt` and `git-status.txt` record the checkout revision and changed paths. Python code still runs from the working tree. Commit local changes for a restorable revision.
- `jobs.log` records training job, follow-up job and starting step. Slurm logs are under `.slurm/`.
- `data/data.sha256` verifies the generated training and validation Parquet files on resume. Model and upstream dataset revisions are not pinned, so a new run may resolve different upstream files.
- Full runs also save `eval-tasks.sh`. Set `TASKS` to a comma-separated task list to customize it at launch.

The common scheduler is `xsdpo.sh`. The original CLI remains available for compatibility. Run `scripts/hyperion/test_training.sh` to exercise the launchers with simulated Slurm commands.

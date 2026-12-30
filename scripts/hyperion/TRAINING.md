# Hyperion XSDPO settings

Use [xsdpo.sh](train/xsdpo.sh) for submission, training and 12B continuation. The launcher accepts one model and an optional unique `RUN_ID`. It uses a timestamp by default.

| Argument | Hugging Face model | GPUs | Partition | Wall time |
|---|---|---:|---|---|
| E4B | google/gemma-4-E4B-it | 8 | hitz-exclusive | 10 days |
| OLMo | allenai/Olmo-3-7B-Instruct | 8 | hitz-exclusive | 10 days |
| 12B | google/gemma-4-12B-it | 32 | general | 24 hours |
| 12B-16gpu | google/gemma-4-12B-it | 16 | general | 24 hours |

## Prepare the environment

The worker needs the Hyperion Apptainer image, a compatible Python environment, a local `.env` with `HF_TOKEN`, and executable `~/bin/slack_notify.py`. The launcher uses the repository's `verl` package. Set `SDPO_CONTAINER_IMAGE`, `SDPO_CONTAINER_ENV` or `HF_HOME` to override the defaults. The default vLLM 0.23.0 image uses the matching OpenTelemetry exporter under `runtime/gemma4-12b-runtime/`.

The Parquet files stay local. On a new checkout, use the same prepared data as the reference runs or regenerate it with the training environment. Verify both files against the tracked checksums before submission.

```bash
data_dir=datasets/xsdpo-macereason-1000x6-seed42
python data/prepare_macereason_math.py --output-dir "$data_dir" \
    --languages bn,en,es,te,th,zh --max-train-groups 1000 --seed 42 --test-all-languages
(cd "$data_dir" && sha256sum --check data.sha256)
```

If verification fails, check the dataset revision and Parquet writer version. Changing a checksum changes which data the launcher accepts.

## Training behavior

All three models use full fine-tuning at 1e-6 for 50 steps. Each batch contains 256 prompts with eight rollouts per prompt. The sampler takes 42 complete six-language groups and four translations from one more group, always retaining English. It skips unfilled batches at the end of each epoch.

The [peer selection code](../../verl/trainer/ppo/peer_distillation.py) supplies a verified same-language peer for correct responses, falling back to a verified final answer. These rows use forward KL. Failed responses use reverse KL with a successful English reference. Rows without usable guidance are masked from distillation. The teacher copies the actor every two steps. The global KL reference stays frozen.

## Logs and recovery

Read `.slurm/<job-name>-<job-id>.out` and `.slurm/<job-name>-<job-id>.err`. The launcher saves public settings, job IDs, dataset checksums, checkpoints and rollouts in `checkpoints/<experiment>/`. Python source runs from the working tree. Validation and checkpointing run every 10 steps. The 12B follow-up resubmits after a timeout only if a new checkpoint exists and training is incomplete.

Run `scripts/hyperion/test_training.sh` for a simulated launch and recovery test. Run `python -m pytest tests/trainer/ppo/test_peer_distillation_on_cpu.py` to check the sampler, teacher, KL loss and configuration.

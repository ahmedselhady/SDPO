# Hyperion training

Use [the XSDPO script](train/xsdpo.sh) for Gemma E4B, Gemma 12B and OLMo 3 7B Instruct. Run from the repository root.

```bash
scripts/hyperion/train/xsdpo.sh --dry-run E4B
scripts/hyperion/train/xsdpo.sh --dry-run 12B
scripts/hyperion/train/xsdpo.sh --dry-run OLMo
```

Remove `--dry-run` to submit the selected model. The script calls Slurm itself. Each submission creates a fresh checkpoint directory and saves its own copy of the script.

See [training settings](TRAINING.md) for runtime dependencies, logs and timeout handling.

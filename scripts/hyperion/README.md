# Hyperion training

Use [the XSDPO script](train/xsdpo.sh) for Gemma E4B, Gemma 12B and OLMo 3 7B Instruct. Run from the repository root.

```bash
scripts/hyperion/train/xsdpo.sh --dry-run E4B
scripts/hyperion/train/xsdpo.sh --dry-run 12B
scripts/hyperion/train/xsdpo.sh --dry-run OLMo
```

Remove `--dry-run` to submit the selected model. The script calls Slurm itself. Each submission creates a fresh checkpoint directory and saves its own copy of the script.

See [training settings](TRAINING.md) for runtime dependencies, logs and timeout handling.

## Runtime setup

From the repository root on Hyperion, run `scripts/hyperion/setup_runtime.sh --install` once per fresh checkout. This requires Apptainer and network access to Docker Hub and PyPI. It populates the Git-ignored `runtime/` directory with the training and export images, a Python environment and package overlays.

Run `scripts/hyperion/setup_runtime.sh --check` to verify the files and test imports inside both images offline. This skips GPU training and checkpoint uploads. Existing runtime directories are reused, so rerunning the installer may leave an incomplete environment in place.

# XSDPO installation and scale-up handoff for Codex

Install the current SDPO training code on the destination GPU cluster. Inspect the site first, port the launcher, and verify the installation. Use the existing 32-GPU Gemma 4 12B preset as the initial scale-up candidate on four 8-GPU NVIDIA nodes. Confirm the intended experiment before spending GPU hours. A change from the 16-GPU preset also changes optimization. Preserve the 16-GPU recipe if the goal is a controlled throughput comparison.

## 1. Restore the exact training sources

Use a fresh directory on shared storage with the same absolute path on every node. Put the accompanying private file `xsdpo-overlay.tar.gz` in its parent. The branch includes the training code. Use the archive only for prepared data. Keep it within approved storage. It excludes credentials, cached weights, checkpoints, notifier credentials and runtime binaries. Extract only the dataset paths below to preserve the checked-out source.

```bash
set -euo pipefail
echo 'd0c5009609d3b64d28c65a02df4345901e0d0c2fd6d664f3844912f3d349d1f9  xsdpo-overlay.tar.gz' | sha256sum -c -
git clone --branch validate/gemma4-e2b https://github.com/ahmedselhady/SDPO.git SDPO
cd SDPO
git rev-parse HEAD
git switch -c xsdpo-destination
tar -xzf ../xsdpo-overlay.tar.gz datasets/{xsdpo-macereason-1000x6-seed42,e4b-peer7,e4b-peer_en}/{train,test}.parquet
mkdir -p .slurm checkpoints
for d in datasets/{xsdpo-macereason-1000x6-seed42,e4b-peer7,e4b-peer_en}; do
    (cd "$d" && sha256sum -c data.sha256)
done
bash scripts/hyperion/test_training.sh
```

Read AGENTS.md. Interpret the Hyperion repository path as the local checkout on the destination. Keep the working tree stable while jobs are queued or running. The worker reads live files. The branch includes the fixed peer7 sampler, the Ray cwd fix, Gemma actor changes and runtime installer. Keep the private archive available for the Parquet files. Do not commit the data or secrets.

## 2. Inventory the destination

- Determine scheduler, account, partition, QoS, limits, GPUs per node, GPU memory, driver, CPU/RAM, shared filesystem, node-local temporary space, network interface, container support and outbound access. On Slurm inspect `sinfo -o '%P %l %G %c %m'`, `scontrol show partition` and the site's example GPU jobs. Run `nvidia-smi` and `df -h /dev/shm "$PWD"` inside an allocation.
- Confirm all nodes can access the same checkout, runtime, model cache, data and checkpoint paths. Budget storage for two images, model weights, optimizer state, checkpoints and rollouts. Verify quota and inode limits. The reference requests 32 CPUs, 768 GiB RAM and 8 GPUs per node with a 40 GiB Ray object store per node. Adapt to the hardware.
- The supplied route assumes Slurm, NVIDIA and Apptainer. On another scheduler map allocation, per-node process launch, job IDs, logs, status and timeout dependencies to its equivalents. If Apptainer is unavailable, use a supported container runner with the same base images, mounts and Python overlays. Revalidate imports and CUDA before training.

## 3. Install the runtime

Edit `scripts/hyperion/setup_runtime.sh` first. Replace the Hyperion module name and hardcoded /scratch bind with available modules and actual shared roots. Bind the checkout and external caches at identical paths. Check the same mounts in the training scripts. If downloads are restricted, stage images and wheels from an approved connected host. Rebuild the venv at its final path inside the image. The installer skips existing directories, so inspect incomplete installs before retrying.

```bash
bash scripts/hyperion/setup_runtime.sh --install
bash scripts/hyperion/setup_runtime.sh --check
```

The installer pulls vLLM 0.23.0 for training and 0.19.1 for export, creates a Python 3.12 system-site-packages venv, installs scripts/hyperion/container-requirements.txt with --no-deps, and stages OpenTelemetry Prometheus 0.61b0 and a separate Transformers 5.12.1 overlay. The image provides core packages. Hyperion training imports reported torch 2.11.0+cu130 and Transformers 5.12.0. Preserve the training exporter precedence. Record image hashes, package versions and the destination driver. Check the actual driver against the CUDA image and site policy before retaining the Hyperion driver compatibility workaround.

Configure HF_HOME and CACHE_DIR in the submission environment before launching. Use a private, trusted, mode-600 .env in the repository containing HF_TOKEN via the site's secret mechanism. The shell sources this file. Never print or transfer the original credentials. Verify access to google/gemma-4-12B-it or google/gemma-4-E4B-it and prefetch the selected model and tokenizer into the shared cache if workers are offline. Record the model revision. Configure tracking credentials or offline logging. Install an executable notification adapter at ~/bin/slack_notify.py or update NOTIFY consistently. Preserve submission, worker, failure and continuation notifications for training and evaluation. Use a mock for isolated tests.

## 4. Port the launcher and choose a profile

Keep scripts/hyperion/train/xsdpo.sh as the single submission and worker entry point. Change the destination copy under scripts/. Avoid submitting the shell file directly with sbatch. Inspect the profile cases, resources array, peer arguments, submit_training, --after handler and srun steps. The general partition name currently controls both A100 constraints and follow-up scheduling. Replace these conditions deliberately, including the follow-up account and partition. Retain separate .slurm/%x-%j.out and .slurm/%x-%j.err files for every job.

| Argument | GPUs | Prompts × rollouts/update | Updates | Data and code |
|---|---:|---:|---:|---|
| 12B-16gpu | 16 | 64 × 8 | 200 | 1000 × 6, root verl |
| 12B | 32 | 256 × 8 | 50 | 1000 × 6, root verl |
| --peer peer7 | 8 | 168 × 4 | 313 | 7500 × 7, peer7/verl |
| --peer peer_en | 8 | 24 × 4 | 313 | 7500 English, peer_en/verl |

Both 12B presets use full tuning, LR 1e-6 and 12,800 prompt slots. They have different update counts, group packing and validation cadence per prompt. For a controlled scale-up, decouple NNODES and GPUS_PER_NODE from the alias, preserve train and PPO batch sizes, rollouts, LR, teacher sync, validation and step count. Update Slurm GRES, Ray and trainer settings together. Verify the resolved config on the worker. Plain E4B selects a different six-language experiment. The 12B-lora dataset is outside this handoff.

- For peer profiles, adapt both the submission arguments and the selected profile's settings.env and phase.sh. Set SDPO_NNODES and SDPO_GPUS_PER_NODE consistently. Ensure one Ray daemon per node. Preserve profile-first PYTHONPATH and verify verl.__file__ from the worker directory. These profiles use separate code copies. The root main_ppo.py cwd fix does not reach them. Preserve LOCAL_ONLY=1 and check resume behavior separately.
- Keep the root worker's explicit --pwd and XSDPO_WORKER_DIR pointing at the shared checkout. Verify os.getcwd() and both dataset loads inside a Ray actor. For peers use a stable working directory that preserves profile imports. Review absolute paths, module loads, cache defaults and binds in each active script.
- Check rollout samples divide evenly across participating workers, tensor parallel groups fit, and PPO mini/microbatches are valid after sharding. At TP 1, 256 × 8 gives 64 samples/GPU on 32 GPUs and 32 on 64. Peer7 gives 672 samples, divisible by 32 but not 64. For 64 GPUs, 32 groups × 7 × 4 gives 896 samples and 235 batches per epoch. This changes the experiment and requires updating prompt accumulation, group count and step budget together. Keep the original batch when possible.
- Check Ray head IP, reachable ports, inter-node NCCL transport, shared memory and per-node compile caches. The launcher waits for the expected node and GPU counts. Confirm a cross-node collective before a long run. Use the site's recommended fabric settings.

## 5. Verify in stages

Run from the checkout. The simulated test uses mocked Slurm and notification tools and checks Hyperion defaults. Adjust expectations for intentional site changes.

```bash
launcher=scripts/hyperion/train/xsdpo.sh
bash -n "$launcher"
"$launcher" --dry-run 12B
"$launcher" --dry-run 12B-16gpu
"$launcher" --peer peer7 --dry-run
"$launcher" --peer peer_en --dry-run
```

Inside the destination training container, verify torch.cuda.device_count(), a CUDA tensor operation, Ray, vLLM, Transformers, math_verify and the expected local verl import. Run `python -m pytest -q tests/trainer/ppo/test_peer_distillation_on_cpu.py` with pytest available. Verify the train and validation checksums from every node. Dry-run output alone does not exercise the worker.

For an authorized smoke test, add a temporary explicit test preset to the same launcher, propagated to worker and handler. Use a unique experiment, two updates, save and validate every step, a small validation subset and the intended distributed topology. Disable automatic continuation for this test. Check actual rollout, reward, finite loss, optimizer update, peer selection, checkpoint shards, validation and reload from step 1. Verify notifications, distinct logs, throughput and peak memory. Increase context and batch to production values before declaring capacity. Do not reuse the smoke checkpoint for production.

After validation, use the chosen production preset, for example `scripts/hyperion/train/xsdpo.sh 12B` for the four-node recipe. Verify the Slurm allocation, follow-up dependency and checkpoints/<experiment>/jobs.tsv. Root continuation only resubmits after TIMEOUT with checkpoint progress and remaining steps. Report changed files, resolved configuration, test results, job IDs and any remaining blockers to the user.

## Source-side verification

The original base d19436c plus the training overlay passed the mocked launcher and recovery test, four profile previews and all six Parquet checksums. The source check used a local Git archive. Remote clone access, clean installation, destination networking, GPU training and checkpoint reload still require destination validation.

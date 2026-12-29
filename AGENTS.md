# Slurm jobs

Enable the job notifier for every training and evaluation submission. On Hyperion use ~/bin/slack_notify.py and check that the launcher and worker keep notifications enabled.

Use and update `scripts/hyperion/train/xsdpo.sh` for all future Hyperion training submissions. Keep this as the only training launcher and worker. Write separate Slurm stdout and stderr logs directly to `.slurm/%x-%j.out` and `.slurm/%x-%j.err`, including for continuation jobs.

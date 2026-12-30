#!/scratch/asalem/SDPO-venv/bin/python
"""Audit SDPO checkpoint uploads and optionally reclaim their local storage."""

import argparse
import hashlib
import json
import os
import re
import shutil
from collections import defaultdict
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[3]
ACCOUNT = "ahmedselhady"
COLLECTION = f"{ACCOUNT}/xsdpo-6b06cdf6701c42c94a5992d6"
TRACKER = "latest_checkpointed_iteration.txt"
STEP = re.compile(r"global_step_(\d+)(?:-hf)?")
FAMILY = re.compile(r"-(nemotron-1\.5b|qwen3\.5-4b|qwen-[12](?:\.5)?b|gemma-4-(?:e[24]b|12b)(?:-it)?)-", re.I)


def remote_names(run):
    names = [run]
    match = FAMILY.search(run)
    if match:
        family = match[1]
        settings = run.removeprefix("GRPO-").removeprefix("macereason-math-").replace(match[0], "-", 1)
        prefix = "GRPO" if run.startswith("GRPO-") else "XSDPO"
        names.append(f"{prefix}-{family}-{settings}")
        if family.casefold() == "qwen3.5-4b" and "-8gpu-groups2" in settings:
            names.append(f"{prefix}-{family}-{settings.replace('-8gpu-groups2', '', 1)}")
    return names


def remote_steps(api, models, run):
    candidates = defaultdict(list)
    for name in remote_names(run):
        base = f"{ACCOUNT}/{name}".casefold()
        if repo := models.get(base):
            refs = api.list_repo_refs(repo)
            tags = {int(match[1]): ref.target_commit for ref in refs.tags
                    if (match := re.fullmatch(r"step-(\d+)", ref.name))}
            if tags and api.model_info(repo).sha != tags[max(tags)]:
                print(f"  NOTE {repo} main differs from step-{max(tags)}")
            for step, commit in tags.items():
                candidates[step].append((repo, commit))
        standalone = re.compile(re.escape(base) + r"-(?:step-|global_step_)(\d+)")
        for key, repo in models.items():
            if match := standalone.fullmatch(key):
                candidates[int(match[1])].append((repo, "main"))
    return candidates


def verify_model(api, repo, revision, export):
    info = api.model_info(repo, revision=revision, files_metadata=True)
    files = {file.rfilename: file for file in info.siblings}
    for name in ("config.json", "tokenizer.json"):
        if name not in files or not files[name].size:
            raise ValueError(f"missing or empty {name}")
    if "model.safetensors.index.json" in files:
        index = json.loads(Path(api.hf_hub_download(repo, "model.safetensors.index.json", revision=info.sha)).read_text())
        weights = set(index["weight_map"].values())
    else:
        weights = {"model.safetensors"}
    if not weights or any(name not in files or not files[name].size for name in weights):
        raise ValueError("missing or empty model weights")

    if export and export.is_dir():
        local_weights = {path.name: path for path in export.glob("model*.safetensors")}
        if local_weights and local_weights.keys() != weights:
            raise ValueError("local export and Hub have different weight files")
        for name, path in local_weights.items():
            remote = files[name]
            if path.stat().st_size != remote.size or not remote.lfs:
                raise ValueError(f"cannot match local export file {name}")
            with path.open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != remote.lfs.sha256:
                    raise ValueError(f"weight hash differs for {name}")
    return info.sha


def check_raw_checkpoint(path):
    actor = path / "actor"
    world_size = int(json.loads((actor / "fsdp_config.json").read_text())["world_size"])
    expected = {f"model_world_size_{world_size}_rank_{rank}.pt" for rank in range(world_size)}
    shards = {file.name for file in actor.glob("model_world_size_*_rank_*.pt") if file.is_file() and file.stat().st_size}
    if not expected or shards != expected:
        raise ValueError("missing FSDP shards or multiple FSDP layouts")


def audit_run(api, models, run, checkpoints, exports, rollouts):
    tracker = run / TRACKER
    if tracker.is_symlink():
        raise ValueError("checkpoint tracker is a symlink")
    tracker_text = tracker.read_text() if tracker.exists() else None
    latest = int(tracker_text) if tracker_text is not None else None
    candidates = remote_steps(api, models, run.name)
    local_steps = checkpoints.keys() | exports.keys()
    steps = local_steps | candidates.keys()
    if latest is not None:
        steps.add(latest)

    paths = []
    previous_step = 0
    for step in sorted(steps):
        checkpoint = checkpoints.get(step)
        try:
            if checkpoint:
                if latest is not None and step > latest:
                    raise ValueError(f"newer than the local tracker ({latest})")
                check_raw_checkpoint(checkpoint)
            for repo, revision in candidates.get(step, []):
                try:
                    commit = verify_model(api, repo, revision, exports.get(step))
                except Exception as error:
                    print(f"  UNVERIFIED {repo}@{revision}: {error}")
                    continue
                print(f"  VERIFIED step {step}: {repo}@{commit}")
                # Each checkpoint owns rollouts after the preceding saved step.
                paths.extend(path for number, path in rollouts.items() if previous_step < number <= step)
                paths.extend(path for path in (exports.get(step), checkpoint) if path is not None)
                if latest == step:
                    paths.append(tracker)
                break
            else:
                if step in local_steps or latest == step:
                    print(f"  KEEP step {step}: no verified upload")
        except (OSError, ValueError, KeyError) as error:
            print(f"  KEEP step {step}: {error}")
        previous_step = step
    return tracker_text, paths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--apply", action="store_true", help="delete the verified local files, including resume state")
    parser.add_argument("--run", action="append", help="limit to a run path relative to checkpoints/ (repeatable)")
    args = parser.parse_args()
    load_dotenv(ROOT / ".env")
    os.environ.pop("HF_HUB_OFFLINE", None)
    from huggingface_hub import HfApi

    api = HfApi(endpoint="https://huggingface.co")
    if api.whoami()["name"] != ACCOUNT:
        parser.exit(1, f"Expected Hugging Face credentials for {ACCOUNT}.\n")
    models = {model.id.casefold(): model.id for model in api.list_models(author=ACCOUNT)}
    try:
        collection = api.get_collection(COLLECTION)
        print(f"Inspected the XSDPO collection ({len(collection.items)} items).")
    except Exception as error:
        print(f"NOTE XSDPO collection status unverified: {error}")

    root = ROOT / "checkpoints"
    planned = []
    failed = False
    matched = set()
    for directory, subdirs, _ in os.walk(root):
        run = Path(directory)
        subdirs[:] = sorted(name for name in subdirs if not (run / name).is_symlink())
        checkpoints = {}
        exports = {}
        for name in subdirs.copy():
            if match := STEP.fullmatch(name):
                subdirs.remove(name)
                target = exports if name.endswith("-hf") else checkpoints
                target[int(match[1])] = run / name
        rollout_dir = run / "rollouts"
        rollouts = {}
        if "rollouts" in subdirs:
            subdirs.remove("rollouts")
            rollouts = {int(match[1]): path for path in rollout_dir.iterdir()
                        if (match := re.fullmatch(r"(\d+)\.jsonl", path.name))
                        and path.is_file() and not path.is_symlink()}
        relative = str(run.relative_to(root))
        if args.run and relative not in args.run:
            continue
        if not (checkpoints or exports or rollouts):
            continue
        matched.add(relative)
        print(relative)
        try:
            tracker_text, paths = audit_run(api, models, run, checkpoints, exports, rollouts)
        except Exception as error:
            failed = True
            print(f"  UNVERIFIED: {error}")
            continue
        if paths:
            planned.append((run, tracker_text, paths))

    if missing := set(args.run or []) - matched:
        parser.exit(1, f"No checkpoint or rollout files found for: {', '.join(sorted(missing))}\n")

    print(f"{'Cleanup' if args.apply else 'Dry run'}: {sum(len(paths) for _, _, paths in planned)} paths")
    for run, tracker_text, paths in planned:
        tracker = run / TRACKER
        if args.apply and (tracker.is_symlink() or (tracker.read_text() if tracker.exists() else None) != tracker_text):
            failed = True
            print(f"KEEP {run.relative_to(root)}: tracker changed during audit")
            continue
        for path in paths:
            print(f"{'DELETE' if args.apply else 'Would delete'} {path.relative_to(ROOT)}", flush=True)
            if args.apply:
                if path.is_symlink():
                    failed = True
                    print(f"KEEP {path}: path became a symlink")
                elif path.is_dir():
                    shutil.rmtree(path)
                else:
                    path.unlink(missing_ok=True)
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())

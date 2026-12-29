"""Peer demonstrations and periodic teacher snapshots for multilingual SDPO."""

import random

import torch


def peer_targets(successes, groups, languages, eligible, responses, predictions):
    """Return one independent demonstration or answer hint per rollout.

    Failures can learn from a verified English solution. A success with no
    same-language peer receives its final answer, never its own reasoning.
    """
    demonstrations = []
    hints = []
    for i, correct in enumerate(successes):
        language = languages[i] if correct else "en"
        peers = [j for j in eligible.get(groups[i], ()) if j != i and languages[j] == language]
        source = random.choice(peers) if peers else None
        hint = None
        if source is not None:
            demonstrations.append((responses[source], True, source))
        else:
            demonstrations.append((None, False, None))
            if correct and predictions[i] is not None and str(predictions[i]).strip():
                hint = f"Verified final answer: {predictions[i]}. Derive the solution independently."
        hints.append(hint)
    return demonstrations, hints


@torch.no_grad()
def sync_teacher(teacher, actor):
    """Copy matching local FSDP shards without gathering the full model."""
    for (name, target), (source_name, source) in zip(teacher.named_parameters(), actor.named_parameters(), strict=True):
        if name != source_name or target.shape != source.shape:
            raise RuntimeError(f"Teacher shard mismatch: {name}, {source_name}")
        target.copy_(source)

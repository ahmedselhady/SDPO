import random

def choose_peer(i, success, groups, codes, eligible):
    language = codes[i] if success else "en"
    peers = [j for j in eligible.get(groups[i], ()) if j != i and codes[j] == language]
    return random.choice(peers) if peers else None

def refresh(teacher, actor, step):
    if step % 2:
        return False
    for (name, target), (source_name, source) in zip(
        teacher.named_parameters(), actor.named_parameters(), strict=True
    ):
        if name != source_name or target.shape != source.shape:
            raise RuntimeError(f"Teacher shard mismatch: {name}, {source_name}")
        if not source.requires_grad:
            continue
        target.copy_(source.detach())
    return True

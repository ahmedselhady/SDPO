"""Translate Transformers Gemma 4 Unified weights to vLLM checkpoint layout."""


def checkpoint_key(name):
    prefix = "model.embed_vision."
    if name.startswith(prefix):
        suffix = name[len(prefix):]
        if suffix.startswith("multimodal_embedder."):
            return prefix + suffix.removeprefix("multimodal_embedder.")
        if suffix.startswith(("patch_ln1.", "patch_ln2.", "patch_dense.", "pos_norm.")) or suffix == "pos_embedding":
            return "model.vision_embedder." + suffix
    return name


def rollout_weights(state, materialize, adapter=None):
    """Gather one projection at a time. Never modify training tensors in place."""
    for key, tensor in state.items():
        name = key
        if adapter is not None:
            name = name.removeprefix("base_model.model.")
            if ".lora_A." in name or ".lora_B." in name:
                continue
        weight = materialize(tensor)
        if adapter is not None and name.endswith(".base_layer.weight"):
            prefix = key.removesuffix("base_layer.weight")
            a = materialize(state[prefix + "lora_A.default.weight"])
            b = materialize(state[prefix + "lora_B.default.weight"])
            weight = weight.addmm(b.to(weight.dtype), a.to(weight.dtype), alpha=adapter.lora_alpha / adapter.r)
        yield checkpoint_key(name.replace(".base_layer.", ".")), weight

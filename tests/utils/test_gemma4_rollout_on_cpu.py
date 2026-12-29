from types import SimpleNamespace

import torch

from verl.utils.gemma4_rollout import checkpoint_key, order_rotary_buffers, rollout_weights


def test_gemma_vision_layout():
    for key in ["pos_embedding", "patch_ln1.weight", "patch_ln2.bias", "patch_dense.weight", "pos_norm.bias"]:
        assert checkpoint_key("model.embed_vision." + key) == "model.vision_embedder." + key
    projection = "model.embed_vision.embedding_projection.weight"
    assert checkpoint_key("model.embed_vision.multimodal_embedder.embedding_projection.weight") == projection
    assert checkpoint_key(projection) == projection


def test_rollout_merges_only_inference_copy():
    prefix = "base_model.model.model.language_model.layers.0.self_attn.q_proj."
    base = torch.randn(4, 3)
    a, b = torch.randn(2, 3), torch.randn(4, 2)
    original = base.clone()
    state = {
        prefix + "base_layer.weight": base,
        prefix + "lora_A.default.weight": a,
        prefix + "lora_B.default.weight": b,
    }
    weights = dict(rollout_weights(state, lambda x: x, SimpleNamespace(lora_alpha=4, r=2)))
    assert list(weights) == ["model.language_model.layers.0.self_attn.q_proj.weight"]
    torch.testing.assert_close(next(iter(weights.values())), original + 2 * (b @ a))
    torch.testing.assert_close(base, original)


def test_rotary_buffer_order_across_ranks():
    ranks = [torch.nn.Sequential(torch.nn.Module()) for _ in range(2)]
    types = [("full", 256), ("sliding", 128)]
    for rank, order in zip(ranks, [types, types[::-1]], strict=True):
        for kind, size in order:
            for suffix in ("inv_freq", "original_inv_freq"):
                rank[0].register_buffer(f"{kind}_attention_{suffix}", torch.arange(size), persistent=False)
        original = dict(rank.named_buffers())
        order_rotary_buffers(rank)
        assert all(original[name] is tensor for name, tensor in rank.named_buffers())
        assert not rank.state_dict()
    assert list(dict(ranks[0].named_buffers())) == list(dict(ranks[1].named_buffers()))

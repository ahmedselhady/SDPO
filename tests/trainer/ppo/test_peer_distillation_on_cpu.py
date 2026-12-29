import pyarrow as pa
import pytest
import torch
from omegaconf import OmegaConf

from verl.experimental.dataset.sampler import ParallelGroupBatchSampler
from verl.trainer.ppo.core_algos import compute_self_distillation_loss
from verl.trainer.ppo.peer_distillation import peer_targets, sync_teacher
from verl.workers.config.actor import SelfDistillationConfig


def test_independent_peers_and_answer_fallback():
    demos, hints = peer_targets(
        [True, True, True, False, False],
        [1, 1, 1, 1, 2],
        ["es", "es", "en", "bn", "en"],
        {1: [0, 1, 2]},
        ["a", "b", "c", "d", "e"],
        [1, 1, 0, None, None],
    )
    assert [demo[2] for demo in demos] == [1, 0, None, 2, None]
    assert "answer: 0" in hints[2]
    assert all(hints[i] is None for i in [0, 1, 3, 4])


def test_teacher_copy_does_not_alias_actor():
    actor = torch.nn.Linear(3, 2)
    teacher = torch.nn.Linear(3, 2)
    sync_teacher(teacher, actor)
    torch.testing.assert_close(actor.weight, teacher.weight)
    with torch.no_grad():
        actor.weight.zero_()
    assert teacher.weight.count_nonzero()
    with pytest.raises(RuntimeError, match="shard mismatch"):
        sync_teacher(teacher, torch.nn.Linear(2, 2))


def test_peer_kl_direction_gradient_and_masking():
    config = SelfDistillationConfig(peer_sync_interval=2, distillation_topk=2)
    logits = torch.tensor([[[0.6, 0.3, 0.1]]] * 3).log().requires_grad_()
    student = logits.softmax(-1)
    teacher = torch.tensor([[[0.2, 0.3, 0.5]]] * 3)
    mask = torch.ones(3, 1)
    loss, _ = compute_self_distillation_loss(
        mask,
        mask,
        mask,
        config,
        student_topk_log_probs=student[:, :, :2].log(),
        teacher_topk_log_probs=teacher[:, :, :2].log(),
        self_distillation_mask=torch.tensor([1, 1, 0]),
        peer_success=torch.tensor([True, False, True]),
    )
    forward = (teacher[0] * (teacher[0] / student[0]).log()).sum()
    reverse = (student[1] * (student[1] / teacher[1]).log()).sum()
    expected = (forward + reverse) / 2
    torch.testing.assert_close(loss, expected)
    torch.testing.assert_close(
        torch.autograd.grad(loss, logits, retain_graph=True)[0], torch.autograd.grad(expected, logits)[0]
    )


def test_preserve_english_in_trimmed_parallel_groups():
    table = pa.table(
        {"parallel_id": [i // 6 for i in range(6000)], "language": ["es", "bn", "en", "te", "th", "zh"] * 1000}
    )
    config = OmegaConf.create(
        {"train_batch_size": 256, "seed": 42, "parallel_group_batching": {"keep_english_on_trim": True}}
    )

    class Dataset:
        dataframe = table

        def __len__(self):
            return len(table)

    batches = list(ParallelGroupBatchSampler(Dataset(), config))
    assert len(batches) == 23
    assert len({i for batch in batches for i in batch}) == 23 * 256
    for batch in batches:
        assert len(batch) == 256
        assert sum(table["language"][i].as_py() == "en" for i in batch) == 43


def test_launcher_peer_config():
    from pathlib import Path

    from hydra import compose, initialize_config_dir

    from verl.utils import omega_conf_to_dataclass

    root = Path(__file__).resolve().parents[3]
    with initialize_config_dir(config_dir=str(root / "verl/trainer/config"), version_base=None):
        config = compose(
            config_name="sdpo",
            overrides=[
                "actor_rollout_ref.actor.self_distillation.peer_sync_interval=2",
                "+data.parallel_group_batching.keep_english_on_trim=True",
            ],
        )
    distillation = omega_conf_to_dataclass(config.actor_rollout_ref.actor.self_distillation)
    assert distillation.peer_sync_interval == 2
    assert config.data.parallel_group_batching.keep_english_on_trim
    assert SelfDistillationConfig().peer_sync_interval == 0

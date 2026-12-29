from types import SimpleNamespace

import numpy as np
from omegaconf import OmegaConf

from verl import DataProto
from verl.trainer.ppo.ray_trainer import RayPPOTrainer


def test_generation_preserves_validation_languages():
    for loss_mode in ("vanilla", "sdpo"):
        _check_generation(loss_mode)


def _check_generation(loss_mode):
    actor = {"policy_loss": {"loss_mode": loss_mode}}
    config = OmegaConf.create({"actor_rollout_ref": {"actor": actor}, "trainer": {"validation_by_language": True}})
    trainer = SimpleNamespace(config=config, async_rollout_mode=True)
    batch = DataProto.from_dict(non_tensors={"language": np.array(["en", "es"]), "prompt": np.array(["a", "b"])})

    generation = RayPPOTrainer._get_gen_batch(trainer, batch)

    assert batch.non_tensor_batch["language"].tolist() == ["en", "es"]
    assert generation.non_tensor_batch["prompt"].tolist() == ["a", "b"]

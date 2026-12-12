"""Learner update, and one real emulator step when MesenCore.so is built."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from curiosity_rl.dreamerv3.config import Config
from curiosity_rl.mario.bootstrap import write_solid_rom
from curiosity_rl.mario.env import find_library
from curiosity_rl.mario.learner import CuriosityLearner, select_device, twohot_targets
from curiosity_rl.mario.replay import Replay


def test_twohot_endpoints_are_one_hot():
    bins = torch.tensor([-2.0, -1.0, 0.0, 1.0, 2.0])
    target = twohot_targets(torch.tensor([-2.0, 2.0]), bins)
    assert torch.allclose(target[0], torch.tensor([1.0, 0.0, 0.0, 0.0, 0.0]))
    assert torch.allclose(target[1], torch.tensor([0.0, 0.0, 0.0, 0.0, 1.0]))


def test_select_device_prefers_mps_then_cuda_then_cpu(monkeypatch):
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    assert select_device() == torch.device("mps")
    # An explicit device wins even when a GPU is present.
    assert select_device("cpu") == torch.device("cpu")

    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    assert select_device() == torch.device("cuda")

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert select_device() == torch.device("cpu")


def test_learner_update_is_finite():
    learner = CuriosityLearner(Config.small(), horizon=2, device="cpu")
    assert learner.device == torch.device("cpu")
    assert next(learner.agent.parameters()).device.type == "cpu"
    image = torch.randint(0, 256, (2, 4, 64, 64, 3), dtype=torch.uint8)
    batch = {
        "image": image,
        "prev_action": torch.zeros(2, 4, dtype=torch.long),
        "is_first": torch.zeros(2, 4, dtype=torch.bool),
        "is_terminal": torch.zeros(2, 4, dtype=torch.bool),
    }
    batch["is_first"][:, 0] = True
    metrics = learner.update(batch)
    assert all(np.isfinite(value) for value in metrics.values())
    assert metrics["recon"] >= 0.0
    action, state = learner.act(image[0, 0], 0, True, None)
    assert 0 <= action < 8
    assert state["deter"].shape[0] == 1


def test_replay_samples_real_frame():
    replay = Replay(seed=0)
    image = np.full((64, 64, 3), 7, dtype=np.uint8)
    replay.add(image, 0, True, False)
    batch = replay.sample(2, 3)
    assert batch["image"].shape == (2, 3, 64, 64, 3)
    assert int(batch["image"][0, 0, 0, 0, 0]) == 7


@pytest.mark.skipif(find_library() is None, reason="MesenCore.so is not built")
def test_env_step_and_learner_update(tmp_path):
    from curiosity_rl.mario.env import MarioEnv

    rom = write_solid_rom(tmp_path / "solid.nes")
    env = MarioEnv(rom, frame_skip=1, max_episode_steps=30)
    try:
        obs = env.reset()
        assert obs.shape == (64, 64, 3)
        terminal = False
        for _ in range(20):
            obs, terminal, truncated, info = env.step(0)
            assert info["game_mode"] >= 0
            if terminal or truncated:
                break
        assert obs.shape == (64, 64, 3)
        # The bootstrap ROM paints the backdrop, so a black frame means the
        # step API did not actually run the CPU.
        assert float(obs.mean()) > 40.0
    finally:
        env.close()

    replay = Replay()
    replay.add(obs, 0, True, False)
    learner = CuriosityLearner(Config.small(), horizon=2, device="cpu")
    metrics = learner.update(replay.sample(2, 2))
    assert np.isfinite(metrics["loss"])
    assert np.isfinite(metrics["recon"])

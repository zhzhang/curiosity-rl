"""Learner update, and one real emulator step when the Mesen core is built."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from curiosity_rl.dreamerv3.config import Config
from curiosity_rl.mario.bootstrap import write_solid_rom
from curiosity_rl.mario.env import (
    BUTTONS,
    POLICY_BUTTONS,
    find_library,
    find_rom,
    pack_policy,
    pack_report,
    policy_bits,
    unpack_report,
)
from curiosity_rl.mario.learner import CuriosityLearner, LaProp, select_device, twohot_targets
from curiosity_rl.mario.replay import Replay
from curiosity_rl.mario import title as title_screen
from curiosity_rl.mario.title import is_title_screen, title_action
from curiosity_rl.mario.train import (
    build_parser,
    choose_actions,
    default_model,
    owed_updates,
    remote_argv,
)
from curiosity_rl.mario.viewer import Viewer, decode_png, encode_png, error_hotspots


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


def _numbers(value):
    if isinstance(value, dict):
        for item in value.values():
            yield from _numbers(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from _numbers(item)
    else:
        yield float(value)


def test_learner_update_is_finite():
    learner = CuriosityLearner(Config.small(), horizon=2, device="cpu")
    assert learner.device == torch.device("cpu")
    assert next(learner.agent.parameters()).device.type == "cpu"
    image = torch.randint(0, 256, (2, 4, 64, 64, 3), dtype=torch.uint8)
    batch = {
        "image": image,
        "prev_action": torch.zeros(2, 4, len(POLICY_BUTTONS), dtype=torch.long),
        "is_first": torch.zeros(2, 4, dtype=torch.bool),
        "is_terminal": torch.zeros(2, 4, dtype=torch.bool),
    }
    batch["is_first"][:, 0] = True
    metrics = learner.update(batch)
    assert all(np.isfinite(value) for value in _numbers(metrics))
    assert metrics["recon"] >= 0.0
    assert metrics["dyn"] >= 0.0
    assert metrics["rep"] >= 0.0
    assert metrics["loss"] == pytest.approx(
        metrics["recon"]
        + metrics["dyn"]
        + metrics["rep"]
        + metrics["reward"]
        + metrics["cont"]
        + metrics["actor"]
        + metrics["value"],
        rel=1e-4,
        abs=1e-5,
    )
    assert sum(metrics["recon_channels"]) == pytest.approx(metrics["recon"], rel=1e-4, abs=1e-5)
    assert sum(metrics["kl_groups"]) == pytest.approx(metrics["kl"], rel=1e-4, abs=1e-5)
    assert sum(metrics["dyn_groups"]) == pytest.approx(metrics["dyn"], rel=1e-4, abs=1e-5)
    assert sum(metrics["rep_groups"]) == pytest.approx(metrics["rep"], rel=1e-4, abs=1e-5)
    assert sum(metrics["actor_buttons"]) == pytest.approx(metrics["actor"], rel=1e-4, abs=1e-5)
    assert sum(metrics["actor_policy_buttons"]) == pytest.approx(metrics["actor_policy"], rel=1e-4, abs=1e-5)
    assert sum(metrics["actor_entropy_buttons"]) == pytest.approx(metrics["actor_entropy"], rel=1e-4, abs=1e-5)
    assert metrics["actor_policy"] + metrics["actor_entropy"] == pytest.approx(
        metrics["actor"], rel=1e-4, abs=1e-5
    )
    assert len(metrics["recon_channels"]) == 3
    assert len(metrics["kl_groups"]) == learner.config.stoch
    assert len(metrics["actor_buttons"]) == len(POLICY_BUTTONS)
    action, state, recon = learner.act(image[0, 0], 0, True, None)
    assert recon.shape == (64, 64, 3)
    assert recon.dtype == np.uint8
    assert 0 <= action <= 0xFF
    bits = unpack_report(action)
    assert bits.shape == (len(BUTTONS),)
    assert bits[BUTTONS.index("select")] == 0
    assert bits[BUTTONS.index("start")] == 0
    assert set(bits.tolist()) <= {0, 1}
    feat_dim = learner.config.deter + learner.config.stoch * learner.config.classes
    dist = learner.agent.actor(torch.zeros(2, feat_dim))["buttons"]
    assert dist.sample.shape == (2, len(POLICY_BUTTONS))
    assert dist.logits.shape == (2, len(POLICY_BUTTONS), 2)
    assert state["deter"].shape[0] == 1


def test_error_hotspots_mark_the_mismatch():
    seen = np.zeros((8, 8, 3), dtype=np.uint8)
    recon = seen.copy()
    cold = error_hotspots(seen, recon)
    assert int(cold.max()) == 0
    recon[2, 3] = 255
    hot = error_hotspots(seen, recon)
    assert hot[2, 3].mean() > hot[0, 0].mean() + 100


def test_viewer_serves_reconstruction_and_error():
    import json
    import urllib.request

    viewer = Viewer(port=18765)
    viewer.start()
    try:
        frame = np.zeros((16, 16, 3), dtype=np.uint8)
        frame[:, :, 0] = 40
        seen = np.zeros((8, 8, 3), dtype=np.uint8)
        recon = np.zeros((8, 8, 3), dtype=np.uint8)
        recon[1:4, 2:5] = 255
        viewer.set_view(frame, seen, recon)
        for path in ("/frame.png", "/seen.png", "/recon.png", "/error.png"):
            with urllib.request.urlopen(viewer.url + path) as response:
                assert response.status == 200
                assert response.headers["Content-Type"] == "image/png"
                assert response.read(8) == b"\x89PNG\r\n\x1a\n"
        with urllib.request.urlopen(viewer.url + "metrics.json") as response:
            payload = json.loads(response.read())
        assert payload["frame_error"] > 0.05
        page = urllib.request.urlopen(viewer.url).read().decode()
        assert "Reconstruction" in page and 'id="error"' in page
        other = np.zeros((16, 16, 3), dtype=np.uint8)
        other[:, :, 2] = 180
        other_seen = np.zeros((8, 8, 3), dtype=np.uint8)
        other_recon = np.full((8, 8, 3), 40, dtype=np.uint8)
        viewer.set_views([frame, other], [seen, other_seen], [recon, other_recon])
        with urllib.request.urlopen(viewer.url + "/frame/0.png") as response:
            first = response.read()
        with urllib.request.urlopen(viewer.url + "/frame/1.png") as response:
            second = response.read()
        assert first != second
        with urllib.request.urlopen(viewer.url + "/seen/1.png") as response:
            assert response.status == 200
            assert response.read(8) == b"\x89PNG\r\n\x1a\n"
        with urllib.request.urlopen(viewer.url + "metrics.json") as response:
            payload = json.loads(response.read())
        assert payload["consoles"] == 2
    finally:
        viewer.close()


def test_viewer_keeps_gameplay_and_losses_from_the_start():
    import json
    import urllib.request

    viewer = Viewer(port=18766)
    viewer.start()
    try:
        for moment in range(3):
            frame = np.full((8, 8, 3), moment * 40, dtype=np.uint8)
            seen = np.zeros((8, 8, 3), dtype=np.uint8)
            recon = np.full((8, 8, 3), moment * 10, dtype=np.uint8)
            viewer.set_views([frame], [seen], [recon], step=moment * 8, actions=[0x81 if moment else 0])
        for update in range(300):
            viewer.add_metrics(
                (update + 1) * 8,
                {
                    "loss": 1.0,
                    "recon": 0.25,
                    "dyn": 0.25,
                    "rep": 0.25,
                    "reward": 0.25,
                    "cont": 0.0,
                    "actor": 0.0,
                    "value": 0.0,
                    "kl": 0.5,
                    "recon_channels": [0.1, 0.1, 0.05],
                    "dyn_groups": [0.25],
                    "actor_buttons": [0.0, 0.0],
                },
                update=update + 1,
            )
        with urllib.request.urlopen(viewer.url + "metrics.json?metrics_from=0&play_from=0") as response:
            payload = json.loads(response.read())
        assert payload["metrics_total"] == 300
        assert payload["play_total"] == 3
        assert payload["metrics"][0]["update"] == 1
        assert payload["metrics"][0]["recon_channels"] == [0.1, 0.1, 0.05]
        assert payload["metrics"][-1]["update"] == 300
        assert [item["step"] for item in payload["play"]] == [0, 8, 16]
        assert [item["actions"] for item in payload["play"]] == [[0], [0x81], [0x81]]
        with urllib.request.urlopen(viewer.url + "metrics.json?metrics_from=299&play_from=3") as response:
            tail = json.loads(response.read())
        assert tail["metrics_from"] == 299
        assert len(tail["metrics"]) == 1
        assert tail["play"] == []
        with urllib.request.urlopen(viewer.url + "play/0/frame/0.png") as response:
            first = response.read()
        with urllib.request.urlopen(viewer.url + "play/2/frame/0.png") as response:
            last = response.read()
        assert first != last
        assert first[:8] == b"\x89PNG\r\n\x1a\n"
        page = urllib.request.urlopen(viewer.url).read().decode()
        assert 'id="scrub"' in page and "Parts of one loss" in page
        assert "repeat(4, minmax(0, 1fr))" in page
        assert 'data-action' in page
    finally:
        viewer.close()


def _title_frame() -> np.ndarray:
    from pathlib import Path

    picture = Path(title_screen.__file__).with_name("title_screen.png").read_bytes()
    return decode_png(picture)


def test_title_screen_png_matches_only_its_logo():
    frame = _title_frame()
    assert frame.shape == (240, 256, 3)
    assert decode_png(encode_png(frame)).shape == frame.shape
    assert np.array_equal(decode_png(encode_png(frame)), frame)
    assert is_title_screen(frame)
    assert title_action() == 0x08
    # A Start that is already down must be released. The menu ignores a hold.
    assert title_action(0x08) == 0
    assert title_action(0x09) == 0
    coin = frame.copy()
    coin[24:32] = 0
    assert is_title_screen(coin)
    logo = frame.copy()
    logo[48:64] = 0
    assert not is_title_screen(logo)
    assert not is_title_screen(np.zeros_like(frame))


def test_title_screen_does_not_consult_the_network():
    class Boom:
        def act(self, *args):
            raise AssertionError("the network was consulted")

    frame = _title_frame()
    obs = np.zeros((2, 64, 64, 3), dtype=np.uint8)
    prev = np.zeros(2, dtype=np.int64)
    is_first = np.ones(2, dtype=bool)
    was_title = np.zeros(2, dtype=bool)
    actions, state, recon, title = choose_actions(
        Boom(), [frame, frame], obs, prev, is_first, None, was_title
    )
    assert list(actions) == [0x08, 0x08]
    assert state is None
    assert recon.shape == obs.shape
    assert title.tolist() == [True, True]
    actions, _, _, title = choose_actions(
        Boom(), [frame, frame], obs, np.array([0x08, 0]), is_first, None, title
    )
    assert list(actions) == [0x00, 0x08]
    assert title.tolist() == [True, True]


def test_only_the_non_title_console_is_forwarded():
    seen = {}

    class Recorder:
        def act(self, image, prev, is_first, state):
            count = int(image.shape[0])
            seen["batch"] = count
            seen["first"] = np.asarray(is_first).copy()
            action = np.full(count, 0x81, dtype=np.int64)
            recon = np.zeros((count, 64, 64, 3), dtype=np.uint8)
            recon[:, 0, 0] = 9
            return action, {"deter": torch.ones(count, 3)}, recon

    frame = _title_frame()
    other = np.zeros_like(frame)
    obs = np.zeros((2, 64, 64, 3), dtype=np.uint8)
    actions, state, recon, title = choose_actions(
        Recorder(),
        [frame, other],
        obs,
        np.zeros(2, dtype=np.int64),
        np.zeros(2, dtype=bool),
        None,
        np.array([True, False]),
    )
    assert seen["batch"] == 1
    assert seen["first"].tolist() == [False]
    assert actions.tolist() == [0x08, 0x81]
    assert title.tolist() == [True, False]
    assert state["deter"].shape == (2, 3)
    assert int(state["deter"][1, 0]) == 1
    assert int(state["deter"][0, 0]) == 0
    assert int(recon[1, 0, 0, 0]) == 9
    # The title console was on the title last step and still is, so it stays out.
    actions, state, _, title = choose_actions(
        Recorder(),
        [other, other],
        obs,
        np.zeros(2, dtype=np.int64),
        np.zeros(2, dtype=bool),
        state,
        title,
    )
    assert seen["batch"] == 2
    assert seen["first"].tolist() == [True, False]
    assert actions.tolist() == [0x81, 0x81]


def test_report_packs_simultaneous_buttons():
    pressed = np.zeros(len(BUTTONS), dtype=np.int64)
    pressed[BUTTONS.index("A")] = 1
    pressed[BUTTONS.index("right")] = 1
    report = pack_report(pressed)
    assert report == 0x81
    assert np.array_equal(unpack_report(report), pressed)
    # Select and Start in a stored report never become policy inputs or outputs.
    held = pack_report(np.ones(len(BUTTONS), dtype=np.int64))
    bits = policy_bits(held)
    assert bits.tolist() == [1, 1, 1, 1, 1, 1]
    assert "select" not in POLICY_BUTTONS and "start" not in POLICY_BUTTONS
    assert pack_policy(bits) & 0x0C == 0
    assert pack_policy(bits) == held & ~0x0C


def test_replay_samples_real_frame():
    replay = Replay(seed=0)
    image = np.full((64, 64, 3), 7, dtype=np.uint8)
    replay.add(image, 0x81, True, False)
    batch = replay.sample(2, 3)
    assert batch["image"].shape == (2, 3, 64, 64, 3)
    assert int(batch["image"][0, 0, 0, 0, 0]) == 7
    assert batch["prev_action"].shape == (2, 3, len(POLICY_BUTTONS))
    assert int(batch["prev_action"][0, 0, POLICY_BUTTONS.index("A")]) == 1
    assert int(batch["prev_action"][0, 0, POLICY_BUTTONS.index("right")]) == 1


@pytest.mark.skipif(find_library() is None, reason="Mesen core library is not built")
def test_env_step_and_learner_update(tmp_path):
    from curiosity_rl.mario.env import MarioEnv

    rom = write_solid_rom(tmp_path / "solid.nes")
    env = MarioEnv(rom, frame_skip=1)
    try:
        obs = env.reset()
        assert obs.shape == (64, 64, 3)
        terminal = False
        for _ in range(20):
            obs, terminal, info = env.step(0)
            assert info["game_mode"] >= 0
            if terminal:
                break
        assert obs.shape == (64, 64, 3)
        # The bootstrap ROM paints the backdrop, so a black frame means the
        # step API did not actually run the CPU.
        assert float(obs.mean()) > 40.0
        assert not is_title_screen(env.last_frame)
    finally:
        env.close()

    replay = Replay()
    replay.add(obs, 0, True, False)
    learner = CuriosityLearner(Config.small(), horizon=2, device="cpu")
    metrics = learner.update(replay.sample(2, 2))
    assert np.isfinite(metrics["loss"])
    assert np.isfinite(metrics["recon"])


def test_learner_defaults_match_the_12m_recipe():
    learner = CuriosityLearner(Config.small(), horizon=2, device="cpu")
    group = learner.opt.param_groups[0]
    assert isinstance(learner.opt, LaProp)
    assert group["lr"] == pytest.approx(4e-5)
    assert group["agc"] == pytest.approx(0.3)
    assert group["eps"] == pytest.approx(1e-20)
    assert group["warmup"] == 1000
    assert learner.entropy == pytest.approx(3e-4)
    assert learner.dyn_scale == pytest.approx(1.0)
    assert learner.rep_scale == pytest.approx(0.1)
    assert learner.horizon == 2


def test_laprop_clips_a_large_gradient():
    param = torch.nn.Parameter(torch.ones(4, 3))
    opt = LaProp([param], lr=0.0, agc=0.3, warmup=0)
    param.grad = torch.full((4, 3), 100.0)
    opt.step()
    # ||g|| / ||p|| is 100, so AGC scales the tensor by 0.3 / 100.
    second = opt.state[param]["v"]
    assert torch.allclose(second, torch.full_like(second, 0.001 * 0.09))
    assert torch.equal(param.detach(), torch.ones_like(param))


def test_act_batches_independent_resets():
    learner = CuriosityLearner(Config.small(), horizon=2, device="cpu")
    images = np.zeros((2, 64, 64, 3), dtype=np.uint8)
    images[1] = 255
    actions, state, recon = learner.act(images, np.zeros(2, dtype=np.int64), np.array([True, False]), None)
    assert actions.shape == (2,)
    assert recon.shape == (2, 64, 64, 3)
    assert recon.dtype == np.uint8
    assert state["deter"].shape[0] == 2
    again, state, _ = learner.act(images, actions, np.array([True, False]), state)
    assert again.shape == (2,)
    assert state["deter"].shape[0] == 2


def test_replay_keeps_parallel_episodes_apart():
    replay = Replay(seed=0)
    first = np.full((64, 64, 3), 1, dtype=np.uint8)
    second = np.full((64, 64, 3), 2, dtype=np.uint8)
    replay.add(first, 0x01, True, False, stream=0)
    replay.add(second, 0x80, True, False, stream=1)
    replay.end_episode(0)
    replay.end_episode(1)
    assert len(replay.episodes) == 2
    colors = {int(episode[0]["image"][0, 0, 0]) for episode in replay.episodes}
    assert colors == {1, 2}


def test_remote_argv_forwards_the_viewer_and_drops_the_local_rom():
    argv, port, forward = remote_argv(
        [
            "--modal",
            "--rom",
            "game.nes",
            "--small",
            "--envs",
            "2",
            "--max-steps",
            "10",
            "--port",
            "9001",
            "--host",
            "127.0.0.1",
        ]
    )
    assert forward is True
    assert port == 9001
    assert argv == ["--small", "--envs", "2", "--max-steps", "10", "--port", "9001", "--host", "0.0.0.0"]


def test_remote_argv_strips_equals_form_flags():
    argv, port, forward = remote_argv(["--rom=game.nes", "--host=127.0.0.1"])
    assert forward is True
    assert port == 8765
    assert argv == ["--host", "0.0.0.0"]


def test_remote_argv_without_a_viewer_keeps_the_local_host():
    argv, port, forward = remote_argv(["--no-viewer", "--host", "127.0.0.1", "--modal"])
    assert forward is False
    assert port == 8765
    assert argv == ["--no-viewer", "--host", "127.0.0.1"]


def test_train_defaults_follow_the_paper_200m_run():
    args = build_parser().parse_args([])
    config, size = default_model(False)
    published = Config.size("200m")
    assert size == "200M"
    assert config == published
    assert config.deter == 8192
    assert config.hidden == 1024
    assert config.stoch == 32
    assert config.classes == 64
    assert config.depth == 64
    assert config.units == 1024
    assert default_model(True)[1] == "debug"
    assert args.envs == 16
    # Action repeat and replay ratio are lowered from the paper's 2 and 512.
    assert args.frame_skip == 6
    assert args.batch == 16
    assert args.batch_length == 64
    assert args.horizon == 15
    assert args.replay_ratio == pytest.approx(32)
    assert args.lr == pytest.approx(4e-5)
    assert args.entropy == pytest.approx(3e-4)
    assert args.warmup == 1000
    assert args.small is False
    assert args.modal is False
    assert args.host == "127.0.0.1"
    # Eight env steps, ratio 512, and a 16×64 batch owe four updates.
    assert owed_updates(8, 0, 512, 16, 64) == 4
    assert owed_updates(8, 4, 512, 16, 64) == 0
    assert owed_updates(1, 0, 512, 16, 64) == 0


@pytest.mark.skipif(find_library() is None, reason="Mesen core library is not built")
def test_real_title_screen_matches_until_start():
    from curiosity_rl.mario.env import MarioEnv

    rom = find_rom()
    if rom is None:
        pytest.skip("no NES ROM")
    env = MarioEnv(rom, frame_skip=1)
    try:
        env.reset()
        assert not is_title_screen(env.last_frame)
        for _ in range(40):
            env.step(0)
        assert is_title_screen(env.last_frame)
        left = False
        for _ in range(30):
            env.step(title_action())
            if not is_title_screen(env.last_frame):
                left = True
                break
        assert left
        # Holding Start from power-on never arms the menu. Releasing it,
        # then pressing it, does.
        env.reset()
        for _ in range(80):
            env.step(title_action())
            if is_title_screen(env.last_frame):
                break
        assert is_title_screen(env.last_frame)
        assert env.ram_info()["game_mode"] == 0
        previous = title_action()
        left = False
        for _ in range(8):
            previous = title_action(previous) if is_title_screen(env.last_frame) else 0
            env.step(previous)
            if env.ram_info()["game_mode"] == 1:
                left = True
                break
        assert left
    finally:
        env.close()


@pytest.mark.skipif(find_library() is None, reason="Mesen core library is not built")
def test_two_consoles_stay_independent(tmp_path):
    from curiosity_rl.mario.env import MarioEnv

    rom = write_solid_rom(tmp_path / "solid.nes")
    envs = []
    try:
        envs.append(MarioEnv(rom, frame_skip=1))
        envs.append(MarioEnv(rom, frame_skip=1))
        first, second = envs
        assert first._console != second._console
        seen_a = first.reset()
        seen_b = second.reset()
        assert seen_a.shape == seen_b.shape == (64, 64, 3)
        assert float(seen_a.mean()) > 40.0
        assert float(seen_b.mean()) > 40.0
        first.close()
        again, _, info = second.step(0x80)
        assert again.shape == (64, 64, 3)
        assert float(again.mean()) > 40.0
        assert info["game_mode"] >= 0
    finally:
        for env in envs:
            env.close()

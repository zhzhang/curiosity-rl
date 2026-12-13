"""Continuous curiosity training on NES Super Mario Bros.

The process does not stop after a fixed episode. It keeps playing, stores
frames, and updates the DreamerV3 agent. The policy's reward is the world
model's image reconstruction error.

Defaults follow the paper's 200M model: deterministic size 8192, hidden
1024, 64 classes per stochastic, encoder depth 64, and 1024-unit MLPs.
LaProp at 4e-5 with adaptive gradient clipping 0.3 and a 1000-step warmup,
batches of 16 sequences of length 64, imagination horizon 15, and entropy
3e-4. Sixteen consoles run together. The policy holds each action for 6 NES
frames, and the learner replays 32 steps per environment step.
The core latches each report and steps the frame itself, so the policy runs
once on the batch after those frames, not once per NES frame.

Sync the PyTorch wheel for this machine, then start (after
`sh scripts/build_mesen.sh` and with a ROM in the repo or `--rom`):

    uv sync
    uv run python -m curiosity_rl.mario.train

`uv sync` installs the default macOS wheel (Metal), the CUDA wheel on Linux,
and the CPU wheel on any other platform. Training uses MPS, then CUDA, then
CPU. `--device cpu` forces CPU.

Watch every console at the URL the process prints, which is
http://127.0.0.1:8765/ unless `--port` is set. The page keeps every
gameplay step and every loss from the start of the run, and the parts
that add up to each loss. Drag the slider to scrub.

Pass `--modal` to run this same loop on a Modal A100-40GB. The container
forwards the viewer; open the printed https URL on this machine. A Modal
call lasts at most 24 hours. Omit `--modal` to train on this machine.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import torch

from curiosity_rl.dreamerv3.config import Config
from curiosity_rl.mario.env import MarioEnv, find_rom
from curiosity_rl.mario.learner import CuriosityLearner, select_device
from curiosity_rl.mario.replay import Replay
from curiosity_rl.mario.title import is_title_screen, title_action
from curiosity_rl.mario.viewer import Viewer


def _take_rows(state: dict[str, torch.Tensor] | None, index: np.ndarray):
    if state is None:
        return None
    device = next(iter(state.values())).device
    index_t = torch.as_tensor(index, dtype=torch.long, device=device)
    return {key: value.index_select(0, index_t) for key, value in state.items()}


def _put_rows(
    state: dict[str, torch.Tensor] | None,
    sub: dict[str, torch.Tensor],
    index: np.ndarray,
    count: int,
) -> dict[str, torch.Tensor]:
    device = next(iter(sub.values())).device
    index_t = torch.as_tensor(index, dtype=torch.long, device=device)
    if state is None:
        full = {}
        for key, value in sub.items():
            buf = torch.zeros((count, *value.shape[1:]), dtype=value.dtype, device=device)
            buf.index_copy_(0, index_t, value)
            full[key] = buf
        return full
    for key, value in sub.items():
        state[key].index_copy_(0, index_t, value)
    return state


def choose_actions(learner, frames, obs, prev, is_first, state, was_title):
    """Pick one report per console.

    A console showing the title screen gets a Start press and is left out
    of the network forward. Start that is already held is released, because
    the game only leaves the title on a new press. The first frame after
    the title is marked first for that row, so the recurrent state starts
    clean when the level appears. `was_title` is the previous step's flags;
    the returned flags replace it.
    """
    count = len(frames)
    title = np.fromiter((is_title_screen(frame) for frame in frames), dtype=bool, count=count)
    if was_title.shape != (count,):
        raise ValueError("was_title must have one flag per console")
    previous = np.asarray(prev, dtype=np.int64).reshape(-1)
    if previous.shape != (count,):
        raise ValueError("prev must have one report per console")
    actions = np.fromiter((title_action(int(report)) for report in previous), dtype=np.int64, count=count)
    recon = np.zeros_like(obs)
    play = np.flatnonzero(~title)
    if play.size:
        act_first = np.asarray(is_first, dtype=bool).copy()
        act_first[was_title & ~title] = True
        sub_actions, sub_state, sub_recon = learner.act(
            obs[play], prev[play], act_first[play], _take_rows(state, play)
        )
        actions[play] = np.asarray(sub_actions, dtype=np.int64).reshape(-1)
        recon[play] = sub_recon
        state = _put_rows(state, sub_state, play, count)
    return actions, state, recon, title


def owed_updates(
    env_steps: int,
    updates_done: int,
    replay_ratio: float,
    batch: int,
    length: int,
) -> int:
    """Learner steps still owed so replayed steps / env steps stays at the ratio.

    One update replays ``batch * length`` steps. The ratio counts every
    console's action as one environment step.
    """
    span = batch * length
    if span < 1:
        raise ValueError("batch and length must be positive")
    target = int(env_steps * replay_ratio // span)
    return max(0, target - updates_done)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--rom", type=str, default=None, help="path to a NES ROM")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument(
        "--host",
        default="127.0.0.1",
        help="address the viewer binds (Modal uses 0.0.0.0 so the tunnel can reach it)",
    )
    parser.add_argument("--no-viewer", action="store_true")
    parser.add_argument(
        "--modal",
        action="store_true",
        help="run on a Modal A100-40GB and forward the viewer (omit to train on this machine)",
    )
    parser.add_argument("--small", action="store_true", help="tiny debug widths instead of the 200M model")
    parser.add_argument("--envs", type=int, default=16, help="parallel NES consoles")
    parser.add_argument("--frame-skip", type=int, default=6, help="frames to hold each report (action repeat)")
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--batch-length", type=int, default=64)
    parser.add_argument("--horizon", type=int, default=15)
    parser.add_argument("--replay-ratio", type=float, default=32, help="replayed steps per environment step")
    parser.add_argument("--lr", type=float, default=4e-5)
    parser.add_argument("--entropy", type=float, default=3e-4)
    parser.add_argument("--warmup", type=int, default=1000)
    parser.add_argument(
        "--device",
        default=None,
        help="torch device override (default: mps, then cuda, then cpu)",
    )
    parser.add_argument("--max-steps", type=int, default=None, help="stop after this many env steps (default: run forever)")
    parser.add_argument("--max-updates", type=int, default=None)
    return parser


_ROM_MISSING = (
    "No NES ROM found. Copy Super Mario Bros into this repo as a .nes file "
    "(it is gitignored) or pass --rom PATH. Cartridge bytes are not committed."
)


def require_rom(explicit: str | None) -> Path:
    rom = find_rom(explicit)
    if rom is None:
        raise SystemExit(_ROM_MISSING)
    return rom


def _strip_options(argv: list[str], *, flags: set[str], options: set[str]) -> list[str]:
    """Drop boolean `flags` and `options` that take a value (`--name value` or `--name=value`)."""
    kept: list[str] = []
    skip_value = False
    for arg in argv:
        if skip_value:
            skip_value = False
            continue
        name, sep, _value = arg.partition("=")
        if name in flags:
            continue
        if name in options:
            if sep == "":
                skip_value = True
            continue
        kept.append(arg)
    return kept


def remote_argv(argv: list[str]) -> tuple[list[str], int, bool]:
    """CLI for the Modal container.

    `--modal` only chooses the machine. The ROM is uploaded beside the call
    and read from `MARIO_ROM`, so `--rom` is not a path inside the container.
    The viewer binds every interface; `modal.forward` connects to that port.
    """
    args = build_parser().parse_args(list(argv))
    remote = _strip_options(argv, flags={"--modal"}, options={"--rom"})
    forward = not args.no_viewer
    if forward:
        remote = _strip_options(remote, flags=set(), options={"--host"})
        remote.extend(["--host", "0.0.0.0"])
    return remote, args.port, forward


def default_model(small: bool) -> tuple[Config, str]:
    """Published 200M widths, or the tiny debug net."""
    if small:
        return Config.small(), "debug"
    return Config.size("200m"), "200M"


def _require_modal_cuda() -> None:
    """Refuse a silent CPU fallback after requesting an A100."""
    import torch

    if not torch.cuda.is_available():
        raise SystemExit("Modal requested an A100-40GB, but this container has no CUDA device.")
    props = torch.cuda.get_device_properties(0)
    memory = getattr(props, "total_memory", 0) or getattr(props, "total_mem", 0)
    print(f"gpu {props.name}  {memory / 1024**3:.1f} GiB", flush=True)


def _format_metrics(steps: int, updates: int, metrics: dict[str, float]) -> str:
    return (
        f"step {steps} update {updates} loss {metrics['loss']:.4f} "
        f"recon {metrics['recon']:.4f} dyn {metrics['dyn']:.4f} "
        f"rep {metrics['rep']:.4f} reward {metrics['reward']:.4f} "
        f"cont {metrics['cont']:.4f} actor {metrics['actor']:.4f} "
        f"value {metrics['value']:.4f} intrinsic {metrics['intrinsic']:.4f}"
    )


def run(args: argparse.Namespace) -> None:
    if args.envs < 1:
        raise SystemExit("--envs must be positive")

    rom = require_rom(args.rom)
    if os.environ.get("MODAL_TASK_ID") and args.device is None:
        _require_modal_cuda()

    config, size = default_model(args.small)
    print(
        f"model {size} deter {config.deter}  envs {args.envs}  lr {args.lr:g}  "
        f"batch {args.batch}x{args.batch_length}  horizon {args.horizon}  "
        f"frame_skip {args.frame_skip}  replay_ratio {args.replay_ratio:g}",
        flush=True,
    )
    viewer = None
    envs: list[MarioEnv] = []
    try:
        # Publish the page before the model and consoles load, so a forwarded
        # URL is open while CUDA and the emulator start.
        if not args.no_viewer:
            viewer = Viewer(port=args.port, host=args.host)
            viewer.start()
            print(f"viewer {os.environ.get('CURIOSITY_VIEWER_URL') or viewer.url}", flush=True)
        learner = CuriosityLearner(
            config,
            lr=args.lr,
            horizon=args.horizon,
            entropy=args.entropy,
            warmup=args.warmup,
            device=select_device(args.device),
        )
        replay = Replay()
        for _ in range(args.envs):
            envs.append(MarioEnv(rom, frame_skip=args.frame_skip))
        print(f"rom {rom}", flush=True)
        print(f"device {learner.device}", flush=True)
        print("training continuously; Ctrl-C stops", flush=True)

        obs = np.stack([env.reset() for env in envs])
        prev = np.zeros(args.envs, dtype=np.int64)
        is_first = np.ones(args.envs, dtype=bool)
        state = None
        steps = 0
        updates = 0
        was_title = np.zeros(args.envs, dtype=bool)
        while True:
            frames = [env.last_frame for env in envs]
            actions, state, recon, was_title = choose_actions(
                learner, frames, obs, prev, is_first, state, was_title
            )
            shown = None
            if viewer is not None and all(env.last_frame is not None for env in envs):
                # Keep this moment's pictures. `last_frame` is replaced on the
                # next step, and `obs` is rebound below.
                shown = ([env.last_frame for env in envs], obs, recon)
            for index, env in enumerate(envs):
                replay.add(obs[index], int(prev[index]), bool(is_first[index]), False, stream=index)
            # Latch, then run every console for frame_skip frames. The policy
            # runs again only after the whole batch has finished that repeat.
            nxt = []
            terminals = []
            infos = []
            for index, env in enumerate(envs):
                frame, terminal, info = env.step(int(actions[index]))
                nxt.append(frame)
                terminals.append(terminal)
                infos.append(info)
            obs = np.stack(nxt)
            prev = np.asarray(actions, dtype=np.int64)
            is_first = np.zeros(args.envs, dtype=bool)
            steps += args.envs
            if shown is not None:
                viewer.set_views(shown[0], shown[1], shown[2], step=steps, actions=actions)
            for index, env in enumerate(envs):
                if terminals[index]:
                    replay.add(obs[index], int(prev[index]), False, bool(terminals[index]), stream=index)
                    replay.end_episode(stream=index)
                    obs[index] = env.reset()
                    prev[index] = 0
                    is_first[index] = True
            due = owed_updates(steps, updates, args.replay_ratio, args.batch, args.batch_length)
            metrics = None
            for _ in range(due):
                if args.max_updates is not None and updates >= args.max_updates:
                    break
                metrics = learner.update(replay.sample(args.batch, args.batch_length))
                updates += 1
                if viewer is not None:
                    viewer.add_metrics(steps, metrics, update=updates)
            if metrics is not None:
                print(
                    f"{_format_metrics(steps, updates, metrics)} "
                    f"mode {infos[0]['game_mode']} lives {infos[0]['lives']}",
                    flush=True,
                )
            if args.max_updates is not None and updates >= args.max_updates:
                break
            if args.max_steps is not None and steps >= args.max_steps:
                if updates < 1:
                    metrics = learner.update(replay.sample(args.batch, args.batch_length))
                    updates += 1
                    if viewer is not None:
                        viewer.add_metrics(steps, metrics, update=updates)
                    print(_format_metrics(steps, updates, metrics), flush=True)
                break
    except KeyboardInterrupt:
        print("stopped", flush=True)
    finally:
        for env in envs:
            env.close()
        if viewer is not None:
            viewer.close()


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    if args.modal:
        import modal

        if not modal.is_local():
            raise SystemExit("--modal chooses where to launch. It is not used inside the container.")
        from curiosity_rl.mario.modal_app import launch

        launch(sys.argv[1:] if argv is None else list(argv))
        return
    run(args)


if __name__ == "__main__":
    main()

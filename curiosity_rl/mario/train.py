"""Continuous curiosity training on NES Super Mario Bros.

The process does not stop after a fixed episode. It keeps playing, stores
frames, and updates the DreamerV3 agent. The policy's reward is the world
model's image reconstruction error.

Sync the PyTorch wheel for this machine, then start (after
`sh scripts/build_mesen.sh` and with a ROM in the repo or `--rom`):

    uv sync
    uv run python -m curiosity_rl.mario.train

`uv sync` installs the default macOS wheel (Metal), the CUDA wheel on Linux,
and the CPU wheel on any other platform. Training uses MPS, then CUDA, then
CPU. `--device cpu` forces CPU.

Watch gameplay and the reconstruction loss at the URL the process prints,
which is http://127.0.0.1:8765/ unless `--port` is set.
"""

from __future__ import annotations

import argparse

from curiosity_rl.dreamerv3.config import Config
from curiosity_rl.mario.env import MarioEnv, find_rom
from curiosity_rl.mario.learner import CuriosityLearner, select_device
from curiosity_rl.mario.replay import Replay
from curiosity_rl.mario.viewer import Viewer


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--rom", type=str, default=None, help="path to a NES ROM")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--no-viewer", action="store_true")
    parser.add_argument("--small", action="store_true", help="tiny debug widths instead of the 1M model")
    parser.add_argument("--frame-skip", type=int, default=4)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--batch-length", type=int, default=8)
    parser.add_argument("--horizon", type=int, default=8)
    parser.add_argument("--train-every", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument(
        "--device",
        default=None,
        help="torch device override (default: mps, then cuda, then cpu)",
    )
    parser.add_argument("--max-steps", type=int, default=None, help="stop after this many env steps (default: run forever)")
    parser.add_argument("--max-updates", type=int, default=None)
    args = parser.parse_args()

    rom = find_rom(args.rom)
    if rom is None:
        raise SystemExit(
            "No NES ROM found. Copy Super Mario Bros into this repo as a .nes file "
            "(it is gitignored) or pass --rom PATH. Cartridge bytes are not committed."
        )

    config = Config.small() if args.small else Config.size("1m")
    env = MarioEnv(rom, frame_skip=args.frame_skip)
    device = select_device(args.device)
    learner = CuriosityLearner(config, lr=args.lr, horizon=args.horizon, device=device)
    replay = Replay()
    viewer = None
    if not args.no_viewer:
        viewer = Viewer(port=args.port)
        viewer.start()
        print(f"viewer {viewer.url}", flush=True)
    print(f"rom {rom}", flush=True)
    print(f"device {learner.device}", flush=True)
    print("training continuously; Ctrl-C stops", flush=True)

    obs = env.reset()
    if viewer is not None and env.last_frame is not None:
        viewer.set_frame(env.last_frame)
    prev = 0
    is_first = True
    state = None
    steps = 0
    updates = 0
    try:
        while True:
            action, state = learner.act(obs, prev, is_first, state)
            replay.add(obs, prev, is_first, False)
            obs, terminal, truncated, info = env.step(action)
            if viewer is not None and env.last_frame is not None:
                viewer.set_frame(env.last_frame)
            prev = action
            is_first = False
            steps += 1
            if terminal or truncated:
                replay.add(obs, prev, False, terminal)
                replay.end_episode()
                obs = env.reset()
                prev = 0
                is_first = True
                state = None
                if viewer is not None and env.last_frame is not None:
                    viewer.set_frame(env.last_frame)
            if steps % args.train_every == 0:
                metrics = learner.update(replay.sample(args.batch, args.batch_length))
                updates += 1
                if viewer is not None:
                    viewer.add_metrics(steps, metrics)
                print(
                    f"step {steps} update {updates} recon {metrics['recon']:.4f} "
                    f"kl {metrics['kl']:.4f} actor {metrics['actor']:.4f} "
                    f"intrinsic {metrics['intrinsic']:.4f} mode {info['game_mode']} "
                    f"lives {info['lives']}",
                    flush=True,
                )
            if args.max_updates is not None and updates >= args.max_updates:
                break
            if args.max_steps is not None and steps >= args.max_steps and updates >= 1:
                break
            if args.max_steps is not None and steps >= args.max_steps and args.train_every > args.max_steps:
                # Still run the one learner update the smoke test asks for.
                metrics = learner.update(replay.sample(args.batch, args.batch_length))
                updates += 1
                print(
                    f"step {steps} update {updates} recon {metrics['recon']:.4f}",
                    flush=True,
                )
                break
    except KeyboardInterrupt:
        print("stopped", flush=True)
    finally:
        env.close()
        if viewer is not None:
            viewer.close()


if __name__ == "__main__":
    main()

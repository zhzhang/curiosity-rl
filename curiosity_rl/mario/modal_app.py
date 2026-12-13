"""Run curiosity training on a Modal A100-40GB.

The local command stays `python -m curiosity_rl.mario.train`. Pass `--modal`
to launch this app instead. The container builds the Linux Mesen core (a
macOS dylib cannot be uploaded), installs the locked CUDA wheel, and
forwards the viewer with `modal.forward`. Open the printed https URL on
the machine that started the job.

A function call can run for at most 24 hours.
"""

from __future__ import annotations

import os
from pathlib import Path

import modal

# Pinned to the MesenCE revision the headless patches were written against.
_MESEN_COMMIT = "775651628f7c7339f22200746d80114ca6ba0deb"
_MESEN_LIB = "/opt/curiosity-rl/.mesen/lib/MesenCore.so"
_REPO = Path(__file__).resolve().parents[2]
# Modal's longest function timeout. Training has no shorter default.
_TIMEOUT_SECONDS = 24 * 60 * 60
GPU = "A100-40GB"


def _keep_title_png(path: Path) -> bool:
    """True means leave the file out of the container."""
    return path.name != "title_screen.png" and path.suffix != ".py"


_image = (
    modal.Image.debian_slim(python_version="3.14")
    .apt_install("build-essential", "ca-certificates", "git", "libsdl2-2.0-0")
    .add_local_file(
        _REPO / "scripts" / "build_mesen.sh",
        "/opt/curiosity-rl/scripts/build_mesen.sh",
        copy=True,
    )
    .add_local_file(
        _REPO / "third_party" / "mesen_headless" / "HeadlessApi.cpp",
        "/opt/curiosity-rl/third_party/mesen_headless/HeadlessApi.cpp",
        copy=True,
    )
    .run_commands(
        "git init /opt/MesenCE"
        " && git -C /opt/MesenCE remote add origin https://github.com/nesdev-org/MesenCE.git"
        f" && (git -C /opt/MesenCE fetch --depth 1 origin {_MESEN_COMMIT}"
        f" || git -C /opt/MesenCE fetch origin {_MESEN_COMMIT})"
        " && git -C /opt/MesenCE checkout --detach FETCH_HEAD"
        " && MESEN_SRC=/opt/MesenCE DEBUG=0 JOBS=4"
        " sh /opt/curiosity-rl/scripts/build_mesen.sh > /tmp/mesen-build.log 2>&1"
        " || { tail -n 100 /tmp/mesen-build.log; exit 1; }"
        f" && test -f {_MESEN_LIB}"
        " && rm -rf /opt/MesenCE /tmp/mesen-build.log"
    )
    # Linux resolution of the lockfile selects the CUDA wheel. The project
    # itself is mounted afterwards so Python edits do not rebuild this layer.
    .uv_sync(str(_REPO))
    .env({"MESEN_CORE": _MESEN_LIB})
    # The title picture sits next to the Python that reads it. The default
    # mount keeps only .py files, so name that PNG as something to keep.
    .add_local_python_source("curiosity_rl", ignore=_keep_title_png)
)

app = modal.App("curiosity-rl", image=_image)


def _viewer_url(tunnel: modal.Tunnel) -> str:
    return tunnel.url.rstrip("/") + "/"


@app.function(gpu=GPU, timeout=_TIMEOUT_SECONDS)
def train(argv: list[str], rom: bytes, port: int, forward_viewer: bool) -> None:
    """Train inside the GPU container. `rom` is the cartridge, not a path."""
    rom_path = Path("/tmp/mario.nes")
    rom_path.write_bytes(rom)
    os.environ["MARIO_ROM"] = str(rom_path)
    if not forward_viewer:
        _run(argv)
        return
    # The tunnel stays open for the whole run. The training process binds
    # the viewer on 0.0.0.0 and prints this URL once the server is listening.
    with modal.forward(port) as tunnel:
        os.environ["CURIOSITY_VIEWER_URL"] = _viewer_url(tunnel)
        _run(argv)


def _run(argv: list[str]) -> None:
    from curiosity_rl.mario.train import main

    main(argv)


def launch(argv: list[str]) -> None:
    """Upload the local ROM and run `train` on an A100-40GB."""
    from curiosity_rl.mario.train import build_parser, remote_argv, require_rom

    args = build_parser().parse_args(list(argv))
    if args.envs < 1:
        raise SystemExit("--envs must be positive")
    # Cartridge bytes stay off the image. They ride along with this call.
    rom = require_rom(args.rom).read_bytes()
    remote, port, forward_viewer = remote_argv(argv)
    with modal.enable_output():
        with app.run():
            train.remote(remote, rom, port, forward_viewer)

"""Headless NES environment backed by MesenCE.

`MarioEnv` loads a ROM through the headless API in `MesenCore.so`, steps one
or more frames, and returns a 64×64 RGB observation. Game score is ignored.
Episode ends are read from the Super Mario Bros RAM map (death, game over,
or a drop in the life counter once gameplay has started) so the RSSM can
reset. A step budget truncates an episode that never ends.
"""

from __future__ import annotations

import ctypes
import os
from pathlib import Path

import numpy as np

# NES controller report: A B Select Start Up Down Left Right.
ACTIONS: tuple[int, ...] = (
    0x00,  # idle
    0x80,  # right
    0x81,  # right + A
    0x82,  # right + B
    0x83,  # right + A + B
    0x40,  # left
    0x01,  # A
    0x08,  # start
)

IMAGE_SIZE = 64
# Player state 0x0B is the death spin. Game mode 0x03 is game over.
# Lives and mode live in the 2KB internal RAM, mirrored through $0800.
_PLAYER_STATE = 0x000E
_LIVES = 0x075A
_GAME_MODE = 0x0770
_DYING = 0x0B
_MODE_PLAYING = 0x01
_MODE_GAME_OVER = 0x03


def repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def find_library() -> Path | None:
    """Locate MesenCore.so built by scripts/build_mesen.sh."""
    override = os.environ.get("MESEN_CORE")
    if override:
        path = Path(override)
        return path if path.is_file() else None
    root = repo_root()
    candidates = (
        root / ".mesen" / "lib" / "MesenCore.so",
        root.parent / "MesenCE" / "InteropDLL" / "obj.linux-x64" / "MesenCore.so",
    )
    for path in candidates:
        if path.is_file():
            return path
    return None


def find_rom(explicit: str | os.PathLike[str] | None = None) -> Path | None:
    """Find a local NES ROM. Cartridge bytes are never committed.

    `MARIO_ROM` wins after an explicit path. Otherwise the first `*.nes`
    under the repo (preferring a name that contains "mario") is used.
    """
    if explicit:
        path = Path(explicit)
        if not path.is_file():
            raise FileNotFoundError(path)
        return path
    override = os.environ.get("MARIO_ROM")
    if override:
        path = Path(override)
        if not path.is_file():
            raise FileNotFoundError(path)
        return path
    root = repo_root()
    skip = {".git", ".venv", ".mesen", "third_party", "__pycache__"}
    found: list[Path] = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [name for name in dirnames if name not in skip and not name.startswith(".")]
        for name in filenames:
            if name.lower().endswith(".nes"):
                found.append(Path(dirpath) / name)
    if not found:
        return None
    mario = [path for path in found if "mario" in path.name.lower()]
    return sorted(mario or found)[0]


def downsample(rgb: np.ndarray, size: int = IMAGE_SIZE) -> np.ndarray:
    """Area-average a NES frame to `size`×`size` uint8 HWC.

    256×240 is cropped to 256×192 (exactly 4×3 blocks) before the average.
    Other sizes fall back to nearest-neighbor.
    """
    image = np.ascontiguousarray(rgb)
    if image.ndim != 3 or image.shape[-1] != 3:
        raise ValueError(f"expected HWC RGB, got {image.shape}")
    height, width, _ = image.shape
    if height >= 192 and width >= 256:
        top = (height - 192) // 2
        left = (width - 256) // 2
        image = image[top : top + 192, left : left + 256]
        blocks = image.reshape(size, 192 // size, size, 256 // size, 3)
        return blocks.mean(axis=(1, 3)).astype(np.uint8)
    ys = (np.arange(size) * height / size).astype(np.int32)
    xs = (np.arange(size) * width / size).astype(np.int32)
    return np.ascontiguousarray(image[ys][:, xs])


def _bind(library: ctypes.CDLL) -> None:
    library.HeadlessLoad.argtypes = [ctypes.c_char_p, ctypes.c_char_p]
    library.HeadlessLoad.restype = ctypes.c_bool
    library.HeadlessSetButtons.argtypes = [ctypes.c_uint8]
    library.HeadlessSetButtons.restype = None
    library.HeadlessStep.argtypes = []
    library.HeadlessStep.restype = ctypes.c_bool
    library.HeadlessCopyFrame.argtypes = [
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
    ]
    library.HeadlessCopyFrame.restype = ctypes.c_bool
    library.HeadlessReadRam.argtypes = [ctypes.c_uint16]
    library.HeadlessReadRam.restype = ctypes.c_uint8
    library.HeadlessReset.argtypes = []
    library.HeadlessReset.restype = None
    library.HeadlessRelease.argtypes = []
    library.HeadlessRelease.restype = None


class MarioEnv:
    """One NES console. `step` takes a discrete action index from `ACTIONS`."""

    def __init__(
        self,
        rom: str | os.PathLike[str],
        *,
        library: str | os.PathLike[str] | None = None,
        frame_skip: int = 4,
        max_episode_steps: int = 2000,
        home: str | os.PathLike[str] | None = None,
    ):
        if frame_skip < 1:
            raise ValueError("frame_skip must be positive")
        lib_path = Path(library) if library else find_library()
        if lib_path is None or not lib_path.is_file():
            raise FileNotFoundError(
                "MesenCore.so was not found. Build it with scripts/build_mesen.sh "
                "or set MESEN_CORE to the library path."
            )
        self.rom = Path(rom)
        if not self.rom.is_file():
            raise FileNotFoundError(self.rom)
        self.frame_skip = frame_skip
        self.max_episode_steps = max_episode_steps
        self.home = Path(home) if home else repo_root() / ".mesen" / "home"
        self.home.mkdir(parents=True, exist_ok=True)
        self._lib = ctypes.CDLL(str(lib_path))
        _bind(self._lib)
        if not self._lib.HeadlessLoad(str(self.rom).encode(), str(self.home).encode()):
            raise RuntimeError(f"Mesen failed to load {self.rom}")
        self._capacity = 256 * 240
        self._rgb = (ctypes.c_uint8 * (self._capacity * 3))()
        self._width = ctypes.c_int32(0)
        self._height = ctypes.c_int32(0)
        self.last_frame: np.ndarray | None = None
        self._lives: int | None = None
        self._seen_gameplay = False
        self._episode_steps = 0
        self._closed = False

    def close(self) -> None:
        if not self._closed:
            self._lib.HeadlessRelease()
            self._closed = True

    def __enter__(self) -> MarioEnv:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def read_ram(self, address: int) -> int:
        return int(self._lib.HeadlessReadRam(address & 0xFFFF))

    def _grab(self) -> np.ndarray:
        ok = self._lib.HeadlessCopyFrame(
            self._rgb, self._capacity, ctypes.byref(self._width), ctypes.byref(self._height)
        )
        if not ok:
            raise RuntimeError("Mesen did not return a frame")
        width = int(self._width.value)
        height = int(self._height.value)
        frame = np.ctypeslib.as_array(self._rgb)[: height * width * 3]
        self.last_frame = np.ascontiguousarray(frame.reshape(height, width, 3))
        return downsample(self.last_frame)

    def _buttons_for(self, action: int) -> int:
        try:
            return ACTIONS[action]
        except IndexError as exc:
            raise ValueError(f"action {action} is outside 0..{len(ACTIONS) - 1}") from exc

    def _terminal(self) -> bool:
        """True when Mario is dying, the game is over, or a life was just lost."""
        state = self.read_ram(_PLAYER_STATE)
        mode = self.read_ram(_GAME_MODE)
        lives = self.read_ram(_LIVES)
        terminal = False
        if self._seen_gameplay and (state == _DYING or mode == _MODE_GAME_OVER):
            terminal = True
        if (
            self._seen_gameplay
            and self._lives is not None
            and mode == _MODE_PLAYING
            and lives < self._lives
        ):
            terminal = True
        if mode == _MODE_PLAYING:
            self._seen_gameplay = True
        self._lives = lives
        return terminal

    def ram_info(self) -> dict[str, int]:
        return {
            "player_state": self.read_ram(_PLAYER_STATE),
            "lives": self.read_ram(_LIVES),
            "game_mode": self.read_ram(_GAME_MODE),
        }

    def reset(self) -> np.ndarray:
        self._lib.HeadlessReset()
        self._lib.HeadlessSetButtons(0)
        self._seen_gameplay = False
        self._lives = None
        self._episode_steps = 0
        # One frame so the PPU buffer is the post-reset picture.
        if not self._lib.HeadlessStep():
            raise RuntimeError("Mesen reset step failed")
        return self._grab()

    def step(self, action: int) -> tuple[np.ndarray, bool, bool, dict[str, int]]:
        """Repeat `action` for `frame_skip` frames.

        Returns observation, terminal, truncated, info. Terminal is a life
        loss. Truncated is the step budget. Neither is a task reward.
        """
        self._lib.HeadlessSetButtons(self._buttons_for(action))
        terminal = False
        for _ in range(self.frame_skip):
            if not self._lib.HeadlessStep():
                raise RuntimeError("Mesen frame step failed")
            terminal = terminal or self._terminal()
        self._episode_steps += 1
        truncated = self._episode_steps >= self.max_episode_steps and not terminal
        info = self.ram_info()
        info["episode_steps"] = self._episode_steps
        return self._grab(), terminal, truncated, info

"""Headless NES environment backed by MesenCE.

`MarioEnv` loads a ROM through MesenCE's headless shared library, steps one
or more frames, and returns a 64×64 RGB observation. Game score is ignored.
Episode ends are read from the Super Mario Bros RAM map (death, game over,
or a drop in the life counter once gameplay has started) so the RSSM can
reset. An episode that never loses a life keeps going.

Each env owns one console handle. Several envs share the loaded library.
`step` latches the controller report and then runs `frame_skip` frames.
The core reads that report once per frame and returns; the policy stays
outside the frame loop. Step consoles one after another on this thread.
"""

from __future__ import annotations

import ctypes
import os
import platform
from pathlib import Path

import numpy as np

# Bit order of the NES report Mesen reads: bit 0 is A, bit 7 is Right.
BUTTONS: tuple[str, ...] = (
    "A",
    "B",
    "select",
    "start",
    "up",
    "down",
    "left",
    "right",
)
# Buttons the policy is allowed to choose. Select and Start stay out of the
# network; the title screen injects Start on its own.
POLICY_BUTTONS: tuple[str, ...] = (
    "A",
    "B",
    "up",
    "down",
    "left",
    "right",
)


def pack_report(pressed) -> int:
    """Pack one 0/1 flag per `BUTTONS` entry into a controller report."""
    flags = [int(flag) for flag in pressed]
    if len(flags) != len(BUTTONS):
        raise ValueError(f"expected {len(BUTTONS)} buttons, got {len(flags)}")
    report = 0
    for bit, flag in enumerate(flags):
        if flag:
            report |= 1 << bit
    return report


def policy_bits(report: int) -> np.ndarray:
    """The policy's buttons from a full report. Select and Start are dropped."""
    full = unpack_report(report)
    return np.array([full[BUTTONS.index(name)] for name in POLICY_BUTTONS], dtype=np.int64)


def pack_policy(pressed) -> int:
    """Pack one 0/1 flag per `POLICY_BUTTONS` entry. Select and Start stay unpressed."""
    flags = [int(flag) for flag in pressed]
    if len(flags) != len(POLICY_BUTTONS):
        raise ValueError(f"expected {len(POLICY_BUTTONS)} policy buttons, got {len(flags)}")
    full = np.zeros(len(BUTTONS), dtype=np.int64)
    for name, flag in zip(POLICY_BUTTONS, flags):
        full[BUTTONS.index(name)] = 1 if flag else 0
    return pack_report(full)


def unpack_report(report: int) -> np.ndarray:
    """Split a controller report into one 0/1 flag per button."""
    value = int(report)
    if value < 0 or value > 0xFF:
        raise ValueError(f"button report {report} is outside 0..255")
    return np.array([(value >> bit) & 1 for bit in range(len(BUTTONS))], dtype=np.int64)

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


_LIB_NAMES = ("MesenCore.so", "MesenCore.dylib")


def _mesen_obj_dir() -> str | None:
    """Match the makefile: ``obj.$(MESENOS)-x64`` or ``obj.$(MESENOS)-arm64``."""
    system = platform.system()
    if system == "Linux":
        os_name = "linux"
    elif system == "Darwin":
        os_name = "osx"
    else:
        return None
    machine = platform.machine().lower()
    if machine == "x86_64" or machine.endswith("86"):
        arch = "x64"
    elif machine.startswith("arm") or machine == "aarch64":
        arch = "arm64"
    else:
        return None
    return f"obj.{os_name}-{arch}"


def find_library() -> Path | None:
    """Locate the MesenCE core built by scripts/build_mesen.sh.

    Linux builds ``MesenCore.so``; macOS builds ``MesenCore.dylib``.
    """
    override = os.environ.get("MESEN_CORE")
    if override:
        path = Path(override)
        return path if path.is_file() else None
    root = repo_root()
    candidates = [root / ".mesen" / "lib" / name for name in _LIB_NAMES]
    folder = _mesen_obj_dir()
    if folder is not None:
        obj = root.parent / "MesenCE" / "InteropDLL" / folder
        candidates.extend(obj / name for name in _LIB_NAMES)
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


_CORE: dict[str, ctypes.CDLL] = {}


def _bind(library: ctypes.CDLL) -> None:
    library.HeadlessCreate.argtypes = [ctypes.c_char_p, ctypes.c_char_p]
    library.HeadlessCreate.restype = ctypes.c_void_p
    library.HeadlessDestroy.argtypes = [ctypes.c_void_p]
    library.HeadlessDestroy.restype = None
    library.HeadlessSetButtons.argtypes = [ctypes.c_void_p, ctypes.c_uint8]
    library.HeadlessSetButtons.restype = None
    library.HeadlessStep.argtypes = [ctypes.c_void_p]
    library.HeadlessStep.restype = ctypes.c_bool
    library.HeadlessCopyFrame.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
    ]
    library.HeadlessCopyFrame.restype = ctypes.c_bool
    library.HeadlessReadRam.argtypes = [ctypes.c_void_p, ctypes.c_uint16]
    library.HeadlessReadRam.restype = ctypes.c_uint8
    library.HeadlessReset.argtypes = [ctypes.c_void_p]
    library.HeadlessReset.restype = None


def load_core(path: str | os.PathLike[str]) -> ctypes.CDLL:
    """Load the shared core once. Further envs reuse the same image."""
    key = str(Path(path).resolve())
    library = _CORE.get(key)
    if library is None:
        library = ctypes.CDLL(key)
        _bind(library)
        _CORE[key] = library
    return library


class MarioEnv:
    """One NES console. `step` takes a controller report from `pack_report`."""

    def __init__(
        self,
        rom: str | os.PathLike[str],
        *,
        library: str | os.PathLike[str] | None = None,
        frame_skip: int = 2,
        home: str | os.PathLike[str] | None = None,
    ):
        if frame_skip < 1:
            raise ValueError("frame_skip must be positive")
        lib_path = Path(library) if library else find_library()
        if lib_path is None or not lib_path.is_file():
            raise FileNotFoundError(
                "Mesen core library was not found. Build it with scripts/build_mesen.sh "
                "or set MESEN_CORE to the library path."
            )
        self.rom = Path(rom)
        if not self.rom.is_file():
            raise FileNotFoundError(self.rom)
        self.frame_skip = frame_skip
        self.home = Path(home) if home else repo_root() / ".mesen" / "home"
        self.home.mkdir(parents=True, exist_ok=True)
        self._lib = load_core(lib_path)
        self._console = self._lib.HeadlessCreate(str(self.rom).encode(), str(self.home).encode())
        if not self._console:
            raise RuntimeError(f"Mesen failed to load {self.rom}")
        self._capacity = 256 * 240
        self._rgb = (ctypes.c_uint8 * (self._capacity * 3))()
        self._width = ctypes.c_int32(0)
        self._height = ctypes.c_int32(0)
        self.last_frame: np.ndarray | None = None
        self._lives: int | None = None
        self._seen_gameplay = False
        self._closed = False

    def close(self) -> None:
        if not self._closed:
            self._lib.HeadlessDestroy(self._console)
            self._console = None
            self._closed = True

    def __enter__(self) -> MarioEnv:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def read_ram(self, address: int) -> int:
        return int(self._lib.HeadlessReadRam(self._console, address & 0xFFFF))

    def _grab(self) -> np.ndarray:
        ok = self._lib.HeadlessCopyFrame(
            self._console, self._rgb, self._capacity, ctypes.byref(self._width), ctypes.byref(self._height)
        )
        if not ok:
            raise RuntimeError("Mesen did not return a frame")
        width = int(self._width.value)
        height = int(self._height.value)
        frame = np.ctypeslib.as_array(self._rgb)[: height * width * 3]
        self.last_frame = np.ascontiguousarray(frame.reshape(height, width, 3))
        return downsample(self.last_frame)

    def _buttons_for(self, action: int) -> int:
        report = int(action)
        if report < 0 or report > 0xFF:
            raise ValueError(f"button report {action} is outside 0..255")
        return report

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
        # Reset polls input once, so the report has to be latched first.
        self._lib.HeadlessSetButtons(self._console, 0)
        self._lib.HeadlessReset(self._console)
        self._seen_gameplay = False
        self._lives = None
        # One frame so the PPU buffer is the post-reset picture.
        if not self._lib.HeadlessStep(self._console):
            raise RuntimeError("Mesen reset step failed")
        return self._grab()

    def step(self, action: int) -> tuple[np.ndarray, bool, dict[str, int]]:
        """Hold `action` for `frame_skip` frames.

        `action` is a NES report: each bit is one button, so several can be
        down together. Returns observation, terminal, info. Terminal is a
        life loss, not a task reward. The report is stored before the first
        frame; each frame reads it and returns without asking for a new one.
        """
        self._lib.HeadlessSetButtons(self._console, self._buttons_for(action))
        terminal = False
        for _ in range(self.frame_skip):
            if not self._lib.HeadlessStep(self._console):
                raise RuntimeError("Mesen frame step failed")
            terminal = terminal or self._terminal()
        return self._grab(), terminal, self.ram_info()

"""Title-screen check for the stored Super Mario Bros. title picture.

The coin in the HUD blinks and the title-screen Mario walks, so the match
uses the logo band, which stays still until the attract demo scrolls it
away. A match means the console should receive Start and nothing else.
The game starts on a new press, so a Start that is already down is
released first.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from curiosity_rl.mario.env import BUTTONS, pack_report
from curiosity_rl.mario.viewer import decode_png

# Rows of title_screen.png that hold the logo and the 1-player / 2-player
# menu. The coin above and Mario below this band move while the menu is up.
_LOGO_TOP = 32
_LOGO_BOTTOM = 128
# The band is identical across the title. The demo pulls it off by tens of
# levels, so a small mean absolute error still rejects gameplay.
_MAX_MEAN_ABS = 8.0

_TITLE_LOGO: np.ndarray | None = None


def title_action(previous: int = 0) -> int:
    """Start, or a release when Start is already down.

    Super Mario Bros. reads a new Start press. Holding the button from
    the moment the menu appears does not leave the title screen, so a
    report that already has Start down is answered with every button up.
    """
    pressed = np.zeros(len(BUTTONS), dtype=np.int64)
    pressed[BUTTONS.index("start")] = 1
    start = pack_report(pressed)
    if int(previous) & start:
        return 0
    return start


def _logo() -> np.ndarray:
    global _TITLE_LOGO
    if _TITLE_LOGO is None:
        path = Path(__file__).with_name("title_screen.png")
        image = decode_png(path.read_bytes())
        _TITLE_LOGO = np.ascontiguousarray(image[_LOGO_TOP:_LOGO_BOTTOM])
    return _TITLE_LOGO


def is_title_screen(frame: np.ndarray | None) -> bool:
    """True when `frame` is the stored title screen, ignoring the walking Mario."""
    if frame is None:
        return False
    image = np.ascontiguousarray(frame)
    logo = _logo()
    if image.ndim != 3 or image.shape[0] < _LOGO_BOTTOM or image.shape[1:] != logo.shape[1:]:
        return False
    band = image[_LOGO_TOP:_LOGO_BOTTOM]
    delta = np.abs(band.astype(np.int16) - logo.astype(np.int16)).mean()
    return float(delta) < _MAX_MEAN_ABS

"""Spaces and the DreamerV3 widths published in configs.yaml.

`Config()` is the 200M default. `Config.size("1m")` (and 12m … 400m) applies
the paper's model-size overrides. `Config.small()` applies the `debug` block
used to exercise the same connectivity at tiny widths.
"""

from __future__ import annotations

from dataclasses import dataclass, replace


# Integer / boolean dtypes are categorical. uint8 images are selected by rank
# (shape length 3), not by this set.
DISCRETE_DTYPES = {"bool", "int32", "int64", "uint8"}

# Published RSSM / CNN / MLP widths from dreamerv3/configs.yaml.
MODEL_SIZES: dict[str, dict[str, int]] = {
    "1m": {"deter": 512, "hidden": 64, "classes": 4, "depth": 4, "units": 64},
    "12m": {"deter": 2048, "hidden": 256, "classes": 16, "depth": 16, "units": 256},
    "25m": {"deter": 3072, "hidden": 384, "classes": 24, "depth": 24, "units": 384},
    "50m": {"deter": 4096, "hidden": 512, "classes": 32, "depth": 32, "units": 512},
    "100m": {"deter": 6144, "hidden": 768, "classes": 48, "depth": 48, "units": 768},
    "200m": {"deter": 8192, "hidden": 1024, "classes": 64, "depth": 64, "units": 1024},
    "400m": {"deter": 12288, "hidden": 1536, "classes": 96, "depth": 96, "units": 1536},
}


@dataclass(frozen=True)
class Space:
    """Observation or action space.

    Discrete integer spaces use an exclusive `high`, matching elements.Space:
    `Space(shape=(), dtype="int64", low=0, high=5)` has 5 classes.
    """

    shape: tuple[int, ...] = ()
    dtype: str = "float32"
    low: float | None = None
    high: float | None = None

    @property
    def discrete(self) -> bool:
        return self.dtype in DISCRETE_DTYPES

    @property
    def classes(self) -> int:
        if self.dtype == "bool":
            return 2
        if not self.discrete:
            raise ValueError(f"{self.dtype} space is continuous")
        if self.low is None or self.high is None:
            raise ValueError("discrete spaces need low and high")
        count = int(self.high - self.low)
        if count < 1:
            raise ValueError(f"invalid class count {count}")
        return count


@dataclass(frozen=True)
class Config:
    """Network hyperparameters.

    Defaults match `dreamerv3/configs.yaml` (`defaults.agent`), i.e. the 200M
    model. Stochastic classes stay at 32 for every published size; only the
    debug preset shrinks `stoch`.
    """

    deter: int = 8192
    hidden: int = 1024
    stoch: int = 32
    classes: int = 64
    blocks: int = 8
    act: str = "silu"
    norm: str = "rms"
    unimix: float = 0.01
    rssm_outscale: float = 1.0
    imglayers: int = 2
    obslayers: int = 1
    dynlayers: int = 1
    absolute: bool = False
    free_nats: float = 1.0
    depth: int = 64
    mults: tuple[int, ...] = (2, 3, 4, 4)
    enc_layers: int = 3
    dec_layers: int = 3
    units: int = 1024
    symlog: bool = True
    outer: bool = False
    kernel: int = 5
    strided: bool = False
    bspace: int = 8
    dec_outscale: float = 1.0
    rew_layers: int = 1
    con_layers: int = 1
    policy_layers: int = 3
    value_layers: int = 3
    bins: int = 255
    rew_outscale: float = 0.0
    con_outscale: float = 1.0
    policy_outscale: float = 0.01
    value_outscale: float = 0.0
    minstd: float = 0.1
    maxstd: float = 1.0
    policy_dist_disc: str = "categorical"
    policy_dist_cont: str = "bounded_normal"
    winit: str = "trunc_normal_in"

    @classmethod
    def size(cls, name: str) -> Config:
        """Published model size (`1m` … `400m`)."""
        try:
            widths = MODEL_SIZES[name]
        except KeyError as exc:
            known = ", ".join(MODEL_SIZES)
            raise KeyError(f"unknown model size {name!r}; expected one of {known}") from exc
        return cls(
            deter=widths["deter"],
            hidden=widths["hidden"],
            classes=widths["classes"],
            depth=widths["depth"],
            units=widths["units"],
        )

    @classmethod
    def small(cls) -> Config:
        """`debug` override: same wiring as the published net, tiny widths.

        `configs.yaml` sets `.*\\.layers`, `.*\\.units`, `.*\\.bins`,
        `.*\\.stoch`, `.*\\.classes`, `.*\\.deter`, `.*\\.hidden`,
        `.*\\.blocks`, and `.*\\.depth`. `imglayers`, `obslayers`,
        `dynlayers`, and `bspace` are not `layers` / `blocks`, so they stay
        at the published defaults (2, 1, 1, and 8).
        """
        return replace(
            cls(),
            deter=8,
            hidden=3,
            stoch=2,
            classes=4,
            blocks=4,
            depth=2,
            units=8,
            enc_layers=1,
            dec_layers=1,
            rew_layers=1,
            con_layers=1,
            policy_layers=1,
            value_layers=1,
            bins=5,
        )

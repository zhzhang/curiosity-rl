"""Reward, continue, actor, and critic heads.

Each head is an MLP (`linear → RMSNorm → SiLU`, repeated) plus a
distribution layer, matching `embodied/jax/heads.py`. Reward and value use
symexp two-hot with a zero-initialized output layer (`outscale=0`). The
continue head is a Bernoulli logit. The actor is categorical for discrete
actions and a squashed normal (`tanh` mean, std in `[minstd, maxstd]`) for
continuous actions. Output scale applies only to those final linears, not
to the shared MLP.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

from curiosity_rl.dreamerv3.config import Config, Space
from curiosity_rl.dreamerv3.nets import MLP, Linear, symexp_twohot_bins, twohot_pred


@dataclass
class HeadOut:
    """Forward result of one head.

    `pred` matches the observation or action event shape (argmax for
    categorical, probability for binary, expected bin for two-hot, mean for
    a normal, symlog-space mean for symlog MSE). `sample` is set for the
    actor distributions.
    """

    pred: torch.Tensor
    logits: torch.Tensor | None = None
    sample: torch.Tensor | None = None
    stddev: torch.Tensor | None = None


class Head(nn.Module):
    def __init__(
        self,
        in_features: int,
        space: Space,
        impl: str,
        *,
        outscale: float = 1.0,
        bins: int = 255,
        minstd: float = 0.1,
        maxstd: float = 1.0,
        unimix: float = 0.0,
    ):
        super().__init__()
        self.space = space
        self.impl = impl
        self.minstd = minstd
        self.maxstd = maxstd
        # The reference Head stores unimix, but `categorical` does not use it.
        # The RSSM applies unimix itself when sampling latents.
        self.unimix = unimix
        if impl == "symexp_twohot":
            self.logits = Linear(in_features, (*space.shape, bins), outscale=outscale)
            self.register_buffer("bins", symexp_twohot_bins(bins))
        elif impl == "binary":
            if space.classes != 2:
                raise ValueError(f"binary head expects 2 classes, got {space.classes}")
            self.logit = Linear(in_features, space.shape, outscale=outscale)
        elif impl == "categorical":
            if not space.discrete:
                raise ValueError("categorical head requires a discrete space")
            self.logits = Linear(
                in_features, (*space.shape, space.classes), outscale=outscale
            )
        elif impl in {"mse", "symlog_mse"}:
            self.pred = Linear(in_features, space.shape, outscale=outscale)
        elif impl == "bounded_normal":
            self.mean = Linear(in_features, space.shape, outscale=outscale)
            self.stddev = Linear(in_features, space.shape, outscale=outscale)
        else:
            raise NotImplementedError(impl)

    def forward(self, x: torch.Tensor) -> HeadOut:
        if self.impl == "symexp_twohot":
            logits = self.logits(x)
            return HeadOut(pred=twohot_pred(logits, self.bins), logits=logits)
        if self.impl == "binary":
            logit = self.logit(x)
            return HeadOut(pred=torch.sigmoid(logit), logits=logit)
        if self.impl == "categorical":
            logits = self.logits(x)
            classes = logits.shape[-1]
            probs = torch.softmax(logits.float(), dim=-1)
            index = torch.multinomial(probs.detach().reshape(-1, classes), 1)
            index = index.reshape(logits.shape[:-1])
            return HeadOut(pred=logits.argmax(dim=-1), logits=logits, sample=index)
        if self.impl in {"mse", "symlog_mse"}:
            return HeadOut(pred=self.pred(x))
        if self.impl != "bounded_normal":
            raise NotImplementedError(self.impl)
        raw_mean = self.mean(x)
        mean = torch.tanh(raw_mean)
        stddev = (self.maxstd - self.minstd) * torch.sigmoid(self.stddev(x) + 2.0) + self.minstd
        sample = mean + stddev * torch.randn_like(mean)
        return HeadOut(pred=mean, sample=sample, stddev=stddev)


class DictHead(nn.Module):
    """One `Head` per action or vector key. Keys are sorted."""

    def __init__(
        self,
        in_features: int,
        spaces: dict[str, Space],
        outputs: dict[str, str],
        **kw,
    ):
        super().__init__()
        if set(spaces) != set(outputs):
            raise ValueError(f"spaces {set(spaces)} != outputs {set(outputs)}")
        self._keys = sorted(spaces)
        for key in self._keys:
            self.add_module(key, Head(in_features, spaces[key], outputs[key], **kw))

    def items(self):
        return [(key, getattr(self, key)) for key in self._keys]

    def forward(self, x: torch.Tensor) -> dict[str, HeadOut]:
        return {key: getattr(self, key)(x) for key in self._keys}


class MLPHead(nn.Module):
    def __init__(
        self,
        in_features: int,
        space: Space | dict[str, Space],
        output: str | dict[str, str],
        *,
        layers: int,
        units: int,
        act: str,
        norm: str,
        outscale: float,
        bins: int = 255,
        minstd: float = 0.1,
        maxstd: float = 1.0,
        unimix: float = 0.0,
    ):
        super().__init__()
        self.mlp = MLP(in_features, layers, units, act=act, norm=norm)
        kw = dict(
            outscale=outscale,
            bins=bins,
            minstd=minstd,
            maxstd=maxstd,
            unimix=unimix,
        )
        if isinstance(space, dict):
            if not isinstance(output, dict):
                raise TypeError("dict spaces need a dict of output types")
            self.head = DictHead(self.mlp.out_features, space, output, **kw)
        else:
            if not isinstance(output, str):
                raise TypeError("a single space needs one output type")
            self.head = Head(self.mlp.out_features, space, output, **kw)

    def forward(self, x: torch.Tensor):
        return self.head(self.mlp(x))


class RewardHead(MLPHead):
    def __init__(self, in_features: int, config: Config):
        super().__init__(
            in_features,
            Space(shape=(), dtype="float32"),
            "symexp_twohot",
            layers=config.rew_layers,
            units=config.units,
            act=config.act,
            norm=config.norm,
            outscale=config.rew_outscale,
            bins=config.bins,
        )


class ContinueHead(MLPHead):
    def __init__(self, in_features: int, config: Config):
        super().__init__(
            in_features,
            Space(shape=(), dtype="bool"),
            "binary",
            layers=config.con_layers,
            units=config.units,
            act=config.act,
            norm=config.norm,
            outscale=config.con_outscale,
            bins=config.bins,
        )


class Critic(MLPHead):
    def __init__(self, in_features: int, config: Config):
        super().__init__(
            in_features,
            Space(shape=(), dtype="float32"),
            "symexp_twohot",
            layers=config.value_layers,
            units=config.units,
            act=config.act,
            norm=config.norm,
            outscale=config.value_outscale,
            bins=config.bins,
        )


class Actor(MLPHead):
    def __init__(self, in_features: int, act_space: dict[str, Space], config: Config):
        outputs = {
            key: config.policy_dist_disc if space.discrete else config.policy_dist_cont
            for key, space in act_space.items()
        }
        super().__init__(
            in_features,
            act_space,
            outputs,
            layers=config.policy_layers,
            units=config.units,
            act=config.act,
            norm=config.norm,
            outscale=config.policy_outscale,
            minstd=config.minstd,
            maxstd=config.maxstd,
            unimix=config.unimix,
        )

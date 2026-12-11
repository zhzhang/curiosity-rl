"""DreamerV3 network blocks.

Linear, block-diagonal linear, conv, RMSNorm, and MLP follow
`embodied/jax/nets.py`. symlog / symexp and the symexp two-hot bins follow
the helpers those nets and heads use. Weights use truncated-normal fan-in
init (`trunc_normal_in`): draw N(0, 1) truncated to [-2, 2], then multiply
by `1.1368 * sqrt(1 / fanin) * outscale`.
"""

from __future__ import annotations

import math

import torch
from torch import nn
import torch.nn.functional as F

from curiosity_rl.dreamerv3.config import Space


def symlog(x: torch.Tensor) -> torch.Tensor:
    return torch.sign(x) * torch.log1p(x.abs())


def symexp(x: torch.Tensor) -> torch.Tensor:
    return torch.sign(x) * torch.expm1(x.abs())


def symexp_twohot_bins(n: int) -> torch.Tensor:
    """Bin centers for `symexp_twohot`.

    Odd counts place a bin at 0. The positive half is the negation of the
    negative half so a uniform distribution predicts exactly 0.
    """
    if n < 1:
        raise ValueError(f"bins must be positive, got {n}")
    if n % 2 == 1:
        half = symexp(torch.linspace(-20, 0, (n - 1) // 2 + 1))
        return torch.cat([half, -half[:-1].flip(0)], 0)
    half = symexp(torch.linspace(-20, 0, n // 2))
    return torch.cat([half, -half.flip(0)], 0)


def twohot_pred(logits: torch.Tensor, bins: torch.Tensor) -> torch.Tensor:
    """Expected bin value with a symmetric reduction.

    Summing `probs * bins` left to right leaves a residual at uniform
    initialization. Pairing mirrored bins cancels that residual.
    """
    probs = torch.softmax(logits.float(), dim=-1)
    n = bins.shape[-1]
    if n % 2 == 1:
        mid = (n - 1) // 2
        left = probs[..., :mid] * bins[:mid]
        center = probs[..., mid : mid + 1] * bins[mid : mid + 1]
        right = probs[..., mid + 1 :] * bins[mid + 1 :]
        return center.sum(-1) + (left.flip(-1) + right).sum(-1)
    half = n // 2
    left = probs[..., :half] * bins[:half]
    right = probs[..., half:] * bins[half:]
    return (left.flip(-1) + right).sum(-1)


def apply_act(name: str, x: torch.Tensor) -> torch.Tensor:
    if name == "none":
        return x
    if name == "silu":
        return F.silu(x)
    if name == "gelu":
        return F.gelu(x, approximate="none")
    if name == "relu":
        return F.relu(x)
    if name == "elu":
        return F.elu(x)
    if name == "tanh":
        return torch.tanh(x)
    raise NotImplementedError(name)


def init_trunc_normal_(tensor: torch.Tensor, fanin: int, scale: float = 1.0) -> None:
    if fanin < 1:
        raise ValueError(f"fanin must be positive, got {fanin}")
    with torch.no_grad():
        nn.init.trunc_normal_(tensor, mean=0.0, std=1.0, a=-2.0, b=2.0)
        tensor.mul_(1.1368 * math.sqrt(1.0 / fanin) * scale)


def sample_straight_through(logits: torch.Tensor, unimix: float) -> torch.Tensor:
    """One-hot sample with a straight-through gradient, optional uniform mix."""
    classes = logits.shape[-1]
    log = logits.float()
    if unimix:
        probs = torch.softmax(log, dim=-1)
        probs = (1.0 - unimix) * probs + unimix / classes
        log = probs.clamp_min(1e-8).log()
    probs = torch.softmax(log, dim=-1)
    index = torch.multinomial(probs.detach().reshape(-1, classes), 1)
    index = index.reshape(probs.shape[:-1])
    hard = F.one_hot(index, classes).to(dtype=probs.dtype)
    return hard.detach() + (probs - probs.detach())


def max_pool2d_nhwc(x: torch.Tensor) -> torch.Tensor:
    """Non-overlapping 2x2 max pool. Channels are the last dimension."""
    batch, height, width, channels = x.shape
    if height % 2 or width % 2:
        raise ValueError(f"spatial size must be even, got {(height, width)}")
    x = x.reshape(batch, height // 2, 2, width // 2, 2, channels)
    return x.amax(dim=(2, 4))


def repeat_upsample2d_nhwc(x: torch.Tensor) -> torch.Tensor:
    """Nearest upsample that repeats each pixel along height and width."""
    return x.repeat_interleave(2, dim=-3).repeat_interleave(2, dim=-2)


def concat_spaces(
    values: dict[str, torch.Tensor],
    spaces: dict[str, Space],
    squish=None,
) -> torch.Tensor:
    """Flatten a dict of tensors the way `DictConcat` does (fdims=1).

    Discrete entries become one-hot. Continuous entries are squished
    (symlog for vector observations, identity for actions) and flattened
    into the last dimension. Keys are sorted so the layout is stable.
    """
    squish = squish or (lambda x: x)
    missing = set(spaces) - set(values)
    if missing:
        raise KeyError(f"missing keys {sorted(missing)}")
    pieces: list[torch.Tensor] = []
    bdims: int | None = None
    for key in sorted(spaces):
        space = spaces[key]
        x = values[key]
        if space.dtype == "uint8" and len(space.shape) in (2, 3):
            raise NotImplementedError(f"images are not concatenated ({key})")
        dims = x.ndim - len(space.shape)
        if dims < 1:
            raise ValueError(f"{key} is missing a batch dimension: {tuple(x.shape)}")
        if bdims is None:
            bdims = dims
        elif dims != bdims:
            raise ValueError(f"{key} batch rank {dims} != {bdims}")
        if space.discrete:
            x = F.one_hot(x.long(), space.classes).to(dtype=torch.float32)
        else:
            x = squish(x.float())
        pieces.append(x.reshape(*x.shape[:bdims], -1))
    return torch.cat(pieces, dim=-1)


def _same_pads(size: int, kernel: int, stride: int) -> tuple[int, int]:
    out = math.ceil(size / stride)
    total = max((out - 1) * stride + kernel - size, 0)
    before = total // 2
    return before, total - before


class Linear(nn.Module):
    """Dense map whose output may be a tuple shape, not just a vector."""

    def __init__(
        self,
        in_features: int,
        units: int | tuple[int, ...],
        *,
        bias: bool = True,
        outscale: float = 1.0,
    ):
        super().__init__()
        self.units = (units,) if isinstance(units, int) else tuple(units)
        self.out_features = math.prod(self.units) if self.units else 1
        self.kernel = nn.Parameter(torch.empty(in_features, self.out_features))
        init_trunc_normal_(self.kernel, fanin=in_features, scale=outscale)
        self.bias = nn.Parameter(torch.zeros(self.out_features)) if bias else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = x @ self.kernel
        if self.bias is not None:
            y = y + self.bias
        if self.units:
            return y.reshape(*y.shape[:-1], *self.units)
        return y.reshape(*y.shape[:-1])


class BlockLinear(nn.Module):
    """Block-diagonal linear map used by the RSSM core and the decoder.

    Input and output channels are split into `blocks` independent groups.
    `blocks` must divide both widths.
    """

    def __init__(
        self,
        in_features: int,
        units: int,
        blocks: int,
        *,
        bias: bool = True,
        outscale: float = 1.0,
    ):
        super().__init__()
        if blocks < 1 or blocks > units or units % blocks or in_features % blocks:
            raise ValueError(f"blocks={blocks} does not divide {(in_features, units)}")
        self.units = units
        self.blocks = blocks
        self.kernel = nn.Parameter(
            torch.empty(blocks, in_features // blocks, units // blocks)
        )
        init_trunc_normal_(self.kernel, fanin=in_features, scale=outscale)
        self.bias = nn.Parameter(torch.zeros(units)) if bias else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[-1] % self.blocks:
            raise ValueError(f"input {x.shape[-1]} not divisible by {self.blocks}")
        grouped = x.reshape(*x.shape[:-1], self.blocks, x.shape[-1] // self.blocks)
        y = torch.einsum("...ki,kio->...ko", grouped, self.kernel)
        y = y.reshape(*y.shape[:-2], self.units)
        if self.bias is not None:
            y = y + self.bias
        return y


class Conv2D(nn.Module):
    """Same-padded conv on NHWC tensors.

    `transp=True` is the fractionally strided conv from the reference: repeat
    the image, zero every pixel whose index is not `1 (mod stride)`, then
    convolve with stride 1. That avoids the cuDNN transposed-conv path the
    JAX code works around.
    """

    def __init__(
        self,
        in_channels: int,
        depth: int,
        kernel: int,
        stride: int = 1,
        *,
        transp: bool = False,
        groups: int = 1,
        bias: bool = True,
        outscale: float = 1.0,
    ):
        super().__init__()
        if kernel < 1 or stride < 1:
            raise ValueError(f"invalid kernel/stride {(kernel, stride)}")
        if in_channels % groups or depth % groups:
            raise ValueError(f"groups={groups} does not divide {(in_channels, depth)}")
        self.depth = depth
        self.stride = stride
        self.kernel_size = kernel
        self.transp = transp
        self.groups = groups
        fanin = (in_channels // groups) * kernel * kernel
        self.kernel = nn.Parameter(torch.empty(depth, in_channels // groups, kernel, kernel))
        init_trunc_normal_(self.kernel, fanin=fanin, scale=outscale)
        self.bias = nn.Parameter(torch.zeros(depth)) if bias else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.transp:
            stride = self.stride
            x = x.repeat_interleave(stride, dim=-3).repeat_interleave(stride, dim=-2)
            height, width = x.shape[-3], x.shape[-2]
            idx_h = torch.arange(height, device=x.device)
            idx_w = torch.arange(width, device=x.device)
            mask_h = ((idx_h - 1) % stride == 0).to(x.dtype).view(1, height, 1, 1)
            mask_w = ((idx_w - 1) % stride == 0).to(x.dtype).view(1, 1, width, 1)
            x = x * mask_h * mask_w
            conv_stride = 1
        else:
            conv_stride = self.stride
        nchw = x.permute(0, 3, 1, 2)
        pad_h = _same_pads(nchw.shape[-2], self.kernel_size, conv_stride)
        pad_w = _same_pads(nchw.shape[-1], self.kernel_size, conv_stride)
        nchw = F.pad(nchw, (pad_w[0], pad_w[1], pad_h[0], pad_h[1]))
        y = F.conv2d(
            nchw,
            self.kernel,
            self.bias,
            stride=conv_stride,
            groups=self.groups,
        )
        return y.permute(0, 2, 3, 1)


class Norm(nn.Module):
    """RMSNorm (`impl='rms'`, the DreamerV3 default) or LayerNorm.

    Normalization is over the last dimension. RMSNorm has a learned scale
    and no shift. Epsilon is 1e-4, matching the reference.
    """

    def __init__(self, dim: int, impl: str = "rms", eps: float = 1e-4):
        super().__init__()
        if impl not in {"rms", "layer", "none"}:
            raise NotImplementedError(impl)
        self.impl = impl
        self.eps = eps
        if impl == "none":
            self.scale = None
            self.shift = None
        else:
            self.scale = nn.Parameter(torch.ones(dim))
            self.shift = nn.Parameter(torch.zeros(dim)) if impl == "layer" else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.impl == "none":
            return x
        dtype = x.dtype
        x32 = x.float()
        if self.impl == "rms":
            mean2 = x32.square().mean(dim=-1, keepdim=True)
            y = x32 * torch.rsqrt(mean2 + self.eps) * self.scale
            return y.to(dtype)
        mean = x32.mean(dim=-1, keepdim=True)
        mean2 = x32.square().mean(dim=-1, keepdim=True)
        var = (mean2 - mean.square()).clamp_min(0)
        y = (x32 - mean) * torch.rsqrt(var + self.eps) * self.scale + self.shift
        return y.to(dtype)


class MLP(nn.Module):
    """Stack of `linear → norm → activation`. No output projection."""

    def __init__(
        self,
        in_features: int,
        layers: int,
        units: int,
        *,
        act: str = "silu",
        norm: str = "rms",
    ):
        super().__init__()
        if layers < 0:
            raise ValueError(layers)
        self.n_layers = layers
        self.act_name = act
        self.out_features = units if layers else in_features
        in_dim = in_features
        for i in range(layers):
            self.add_module(f"linear{i}", Linear(in_dim, units))
            self.add_module(f"norm{i}", Norm(units, norm))
            in_dim = units

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for i in range(self.n_layers):
            x = getattr(self, f"linear{i}")(x)
            x = getattr(self, f"norm{i}")(x)
            x = apply_act(self.act_name, x)
        return x

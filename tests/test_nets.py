"""Shape and formula checks for the DreamerV3 blocks."""

import math

import torch

from curiosity_rl.dreamerv3.config import Space
from curiosity_rl.dreamerv3.nets import (
    MLP,
    BlockLinear,
    Conv2D,
    Linear,
    Norm,
    concat_spaces,
    max_pool2d_nhwc,
    symexp,
    symexp_twohot_bins,
    symlog,
    twohot_pred,
)


def test_symlog_roundtrip():
    value = torch.tensor([-1e5, -2.5, -1.0, 0.0, 0.3, 4.0, 1e5])
    assert symlog(torch.zeros(())).item() == 0.0
    assert torch.allclose(symexp(symlog(value)), value, rtol=1e-5, atol=1e-5)


def test_twohot_bins_are_symmetric_and_uniform_predicts_zero():
    for bins in (5, 255):
        centers = symexp_twohot_bins(bins)
        assert centers.shape == (bins,)
        assert torch.all(centers[1:] >= centers[:-1])
        assert centers[bins // 2].abs() == 0
        assert torch.allclose(centers, -centers.flip(0))
        pred = twohot_pred(torch.zeros(4, bins), centers)
        assert torch.allclose(pred, torch.zeros(4), atol=1e-5)


def test_linear_block_linear_and_conv_shapes():
    linear = Linear(5, 7)
    assert linear(torch.randn(2, 3, 5)).shape == (2, 3, 7)
    scalar = Linear(5, ())
    assert scalar(torch.randn(2, 5)).shape == (2,)
    blocked = BlockLinear(16, 8, blocks=4)
    assert blocked(torch.randn(2, 16)).shape == (2, 8)
    assert blocked.kernel.shape == (4, 4, 2)
    conv = Conv2D(3, 4, kernel=5)
    assert conv(torch.randn(2, 8, 8, 3)).shape == (2, 8, 8, 4)
    up = Conv2D(2, 3, kernel=5, stride=2, transp=True)
    assert up(torch.randn(1, 4, 4, 2)).shape == (1, 8, 8, 3)


def test_max_pool_takes_each_2x2_window():
    image = torch.tensor(
        [[[[1.0], [3.0], [0.0], [1.0]], [[2.0], [4.0], [5.0], [0.0]]]],
    )
    pooled = max_pool2d_nhwc(image)
    assert pooled.shape == (1, 1, 2, 1)
    assert torch.equal(pooled.reshape(-1), torch.tensor([4.0, 5.0]))


def test_rms_norm_matches_definition():
    norm = Norm(2, "rms")
    value = torch.tensor([[3.0, 4.0]])
    mean2 = value.square().mean(dim=-1, keepdim=True)
    expected = value * torch.rsqrt(mean2 + norm.eps)
    assert torch.allclose(norm(value), expected)


def test_mlp_is_linear_norm_activation():
    mlp = MLP(5, layers=2, units=6)
    assert mlp(torch.randn(2, 4, 5)).shape == (2, 4, 6)
    assert mlp.linear0.kernel.shape == (5, 6)
    assert mlp.linear1.kernel.shape == (6, 6)
    assert mlp.norm0.scale.shape == (6,)


def test_concat_spaces_one_hot_and_symlog():
    spaces = {
        "vector": Space(shape=(3,), dtype="float32"),
        "token": Space(shape=(), dtype="int64", low=0, high=4),
    }
    batch, time = 2, 5
    raw = torch.tensor([math.e - 1, 0.0, -(math.e - 1)]).repeat(batch, time, 1)
    values = {
        "token": torch.zeros(batch, time, dtype=torch.long),
        "vector": raw,
    }
    flat = concat_spaces(values, spaces, squish=symlog)
    # Keys are sorted, so the one-hot token comes before the symlogged vector.
    assert flat.shape == (batch, time, 4 + 3)
    assert torch.equal(flat[0, 0, :4], torch.tensor([1.0, 0.0, 0.0, 0.0]))
    expected = torch.tensor([1.0, 0.0, -1.0])
    assert torch.allclose(flat[..., 4:], expected.expand_as(flat[..., 4:]))

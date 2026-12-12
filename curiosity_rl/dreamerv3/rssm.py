"""Image/vector encoder, RSSM, and decoder.

The RSSM core is the block-diagonal GRU from `dreamerv3/rssm.py`: separate
projections of the deterministic state, the stochastic state, and the action
are copied into every block, concatenated with that block of the recurrent
state, and mixed by `BlockLinear`. The posterior reads tokens (and, unless
`absolute`, the new deterministic state). The prior reads only the
deterministic state. Categorical latents are straight-through one-hots with
a 1% uniform mixture.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

from curiosity_rl.dreamerv3.config import Config, Space
from curiosity_rl.dreamerv3.heads import DictHead
from curiosity_rl.dreamerv3.nets import (
    MLP,
    BlockLinear,
    Conv2D,
    Linear,
    Norm,
    apply_act,
    concat_spaces,
    max_pool2d_nhwc,
    repeat_upsample2d_nhwc,
    sample_straight_through,
    symlog,
)


def _flat2group(x: torch.Tensor, blocks: int) -> torch.Tensor:
    return x.reshape(*x.shape[:-1], blocks, x.shape[-1] // blocks)


def _group2flat(x: torch.Tensor) -> torch.Tensor:
    return x.reshape(*x.shape[:-2], -1)


def _downsample_factor(n_layers: int, outer: bool) -> int:
    return 2 ** (n_layers - int(outer))


@dataclass
class RSSMOutput:
    deter: torch.Tensor
    stoch: torch.Tensor
    posterior_logits: torch.Tensor
    prior_logits: torch.Tensor
    state: dict[str, torch.Tensor]


class Encoder(nn.Module):
    """Vector MLP and image CNN. Tokens are their concatenation.

    Images are uint8 (or float 0–255) in channels-last layout. Each conv uses
    a kernel of 5 and, unless `strided`, a 2×2 max pool. Vector inputs are
    symlogged when `config.symlog` is set.
    """

    def __init__(self, obs_space: dict[str, Space], config: Config):
        super().__init__()
        self.veckeys = sorted(k for k, s in obs_space.items() if len(s.shape) <= 2)
        self.imgkeys = sorted(k for k, s in obs_space.items() if len(s.shape) == 3)
        if not self.veckeys and not self.imgkeys:
            raise ValueError("encoder needs a vector or an image observation")
        self.obs_space = obs_space
        self.depths = tuple(config.depth * m for m in config.mults)
        self.act_name = config.act
        self.symlog = config.symlog
        self.outer = config.outer
        self.strided = config.strided
        self.n_layers = config.enc_layers
        self.units = config.units

        vec_dim = 0
        for key in self.veckeys:
            space = obs_space[key]
            width = math_prod(space.shape)
            vec_dim += width * space.classes if space.discrete else width
        self.vec_dim = vec_dim

        if self.veckeys:
            in_dim = vec_dim
            for i in range(config.enc_layers):
                self.add_module(f"mlp{i}", Linear(in_dim, config.units))
                self.add_module(f"mlp{i}norm", Norm(config.units, config.norm))
                in_dim = config.units

        self.imgres: tuple[int, int] | None = None
        self.imgdep = 0
        if self.imgkeys:
            res = obs_space[self.imgkeys[0]].shape[:-1]
            if len(res) != 2:
                raise ValueError(f"image shape must be HWC, got {res}")
            for key in self.imgkeys:
                if obs_space[key].shape[:-1] != res:
                    raise ValueError(f"{key} resolution {obs_space[key].shape} != {res}")
            self.imgres = (int(res[0]), int(res[1]))
            self.imgdep = sum(obs_space[k].shape[-1] for k in self.imgkeys)
            factor = _downsample_factor(len(self.depths), config.outer)
            if self.imgres[0] % factor or self.imgres[1] % factor:
                raise ValueError(f"image {self.imgres} is not divisible by {factor}")
            minres = (self.imgres[0] // factor, self.imgres[1] // factor)
            if not (3 <= minres[0] <= 16 and 3 <= minres[1] <= 16):
                raise ValueError(f"bottleneck resolution {minres} is outside [3, 16]")
            in_ch = self.imgdep
            for i, depth in enumerate(self.depths):
                stride = 2 if config.strided and not (config.outer and i == 0) else 1
                self.add_module(f"cnn{i}", Conv2D(in_ch, depth, config.kernel, stride))
                self.add_module(f"cnn{i}norm", Norm(depth, config.norm))
                in_ch = depth
            self.cnn_dim = minres[0] * minres[1] * self.depths[-1]
        else:
            self.cnn_dim = 0

        self.token_dim = (config.units if self.veckeys else 0) + self.cnn_dim

    def forward(self, obs: dict[str, torch.Tensor]) -> torch.Tensor:
        outs: list[torch.Tensor] = []
        batch_shape: tuple[int, ...] | None = None
        if self.veckeys:
            squish = symlog if self.symlog else (lambda x: x)
            vecs = {k: obs[k] for k in self.veckeys}
            x = concat_spaces(vecs, {k: self.obs_space[k] for k in self.veckeys}, squish)
            batch_shape = tuple(x.shape[:-1])
            flat = x.reshape(-1, x.shape[-1])
            for i in range(self.n_layers):
                flat = getattr(self, f"mlp{i}")(flat)
                flat = apply_act(self.act_name, getattr(self, f"mlp{i}norm")(flat))
            outs.append(flat)
        if self.imgkeys:
            imgs = [obs[k].float() for k in self.imgkeys]
            x = torch.cat(imgs, dim=-1) / 255.0 - 0.5
            img_batch = tuple(x.shape[:-3])
            if batch_shape is None:
                batch_shape = img_batch
            elif img_batch != batch_shape:
                raise ValueError(f"image batch {img_batch} != vector batch {batch_shape}")
            flat = x.reshape(-1, *x.shape[-3:])
            for i in range(len(self.depths)):
                flat = getattr(self, f"cnn{i}")(flat)
                if not (self.outer and i == 0) and not self.strided:
                    flat = max_pool2d_nhwc(flat)
                flat = apply_act(self.act_name, getattr(self, f"cnn{i}norm")(flat))
            outs.append(flat.reshape(flat.shape[0], -1))
        assert batch_shape is not None
        tokens = torch.cat(outs, dim=-1)
        return tokens.reshape(*batch_shape, tokens.shape[-1])


class RSSM(nn.Module):
    """Deterministic recurrent state plus categorical stochastic state."""

    def __init__(self, act_space: dict[str, Space], token_dim: int, config: Config):
        super().__init__()
        if config.deter % config.blocks:
            raise ValueError(f"deter {config.deter} not divisible by blocks {config.blocks}")
        if config.blocks > config.deter:
            raise ValueError("blocks cannot exceed deter")
        self.act_space = act_space
        self.token_dim = token_dim
        self.deter = config.deter
        self.hidden = config.hidden
        self.stoch = config.stoch
        self.classes = config.classes
        self.blocks = config.blocks
        self.unimix = config.unimix
        self.absolute = config.absolute
        self.free_nats = config.free_nats
        self.act_name = config.act
        self.obslayers = config.obslayers
        self.imglayers = config.imglayers
        self.dynlayers = config.dynlayers
        self.act_dim = _action_dim(act_space)

        for name, in_dim in (
            ("dynin0", config.deter),
            ("dynin1", config.stoch * config.classes),
            ("dynin2", self.act_dim),
        ):
            self.add_module(name, Linear(in_dim, config.hidden))
            self.add_module(f"{name}norm", Norm(config.hidden, config.norm))

        core_in = config.deter + config.blocks * 3 * config.hidden
        in_dim = core_in
        for i in range(config.dynlayers):
            self.add_module(f"dynhid{i}", BlockLinear(in_dim, config.deter, config.blocks))
            self.add_module(f"dynhid{i}norm", Norm(config.deter, config.norm))
            in_dim = config.deter
        self.dyngru = BlockLinear(in_dim, 3 * config.deter, config.blocks)

        post_in = token_dim if config.absolute else config.deter + token_dim
        for i in range(config.obslayers):
            self.add_module(f"obs{i}", Linear(post_in, config.hidden))
            self.add_module(f"obs{i}norm", Norm(config.hidden, config.norm))
            post_in = config.hidden
        self.obslogit = Linear(
            post_in, config.stoch * config.classes, outscale=config.rssm_outscale
        )

        prior_in = config.deter
        for i in range(config.imglayers):
            self.add_module(f"prior{i}", Linear(prior_in, config.hidden))
            self.add_module(f"prior{i}norm", Norm(config.hidden, config.norm))
            prior_in = config.hidden
        self.priorlogit = Linear(
            prior_in, config.stoch * config.classes, outscale=config.rssm_outscale
        )

    def initial(self, batch_size: int, *, device=None, dtype=None) -> dict[str, torch.Tensor]:
        ref = self.dynin0.kernel
        device = device or ref.device
        dtype = dtype or ref.dtype
        return {
            "deter": torch.zeros(batch_size, self.deter, device=device, dtype=dtype),
            "stoch": torch.zeros(
                batch_size, self.stoch, self.classes, device=device, dtype=dtype
            ),
        }

    def embed_action(self, action: dict[str, torch.Tensor]) -> torch.Tensor:
        return concat_spaces(action, self.act_space)

    def core(
        self, deter: torch.Tensor, stoch: torch.Tensor, action: torch.Tensor
    ) -> torch.Tensor:
        """One block-GRU step. `action` is already embedded."""
        stoch = stoch.reshape(*stoch.shape[:-2], -1)
        scale = torch.maximum(torch.ones_like(action), action.abs()).detach()
        action = action / scale
        blocks = self.blocks
        x0 = apply_act(self.act_name, self.dynin0norm(self.dynin0(deter)))
        x1 = apply_act(self.act_name, self.dynin1norm(self.dynin1(stoch)))
        x2 = apply_act(self.act_name, self.dynin2norm(self.dynin2(action)))
        mix = torch.cat([x0, x1, x2], dim=-1).unsqueeze(-2).repeat_interleave(blocks, dim=-2)
        packed = _group2flat(torch.cat([_flat2group(deter, blocks), mix], dim=-1))
        x = packed
        for i in range(self.dynlayers):
            x = getattr(self, f"dynhid{i}")(x)
            x = apply_act(self.act_name, getattr(self, f"dynhid{i}norm")(x))
        gates = _flat2group(self.dyngru(x), blocks)
        reset, cand, update = gates.split(self.deter // blocks, dim=-1)
        reset = _group2flat(reset)
        cand = _group2flat(cand)
        update = _group2flat(update)
        reset = torch.sigmoid(reset)
        cand = torch.tanh(reset * cand)
        update = torch.sigmoid(update - 1)
        return update * cand + (1 - update) * deter

    def posterior_logits(self, deter: torch.Tensor, tokens: torch.Tensor) -> torch.Tensor:
        tokens = tokens.reshape(*deter.shape[:-1], -1)
        x = tokens if self.absolute else torch.cat([deter, tokens], dim=-1)
        for i in range(self.obslayers):
            x = getattr(self, f"obs{i}")(x)
            x = apply_act(self.act_name, getattr(self, f"obs{i}norm")(x))
        logits = self.obslogit(x)
        return logits.reshape(*logits.shape[:-1], self.stoch, self.classes)

    def prior_logits(self, deter: torch.Tensor) -> torch.Tensor:
        x = deter
        for i in range(self.imglayers):
            x = getattr(self, f"prior{i}")(x)
            x = apply_act(self.act_name, getattr(self, f"prior{i}norm")(x))
        logits = self.priorlogit(x)
        return logits.reshape(*logits.shape[:-1], self.stoch, self.classes)

    def observe(
        self,
        state: dict[str, torch.Tensor],
        tokens: torch.Tensor,
        action: dict[str, torch.Tensor],
        reset: torch.Tensor,
    ) -> RSSMOutput:
        """Teacher-forced posterior over time, plus the prior at every step.

        `reset` (is_first) zeros the recurrent state and the action before the
        core, matching the reference mask. The returned state is the carry
        after the last step.
        """
        if tokens.ndim < 2:
            raise ValueError(f"tokens need batch and time, got {tuple(tokens.shape)}")
        reset = reset.bool()
        if reset.shape != tokens.shape[:2]:
            raise ValueError(f"reset {tuple(reset.shape)} != tokens {tuple(tokens.shape[:2])}")
        deter = state["deter"]
        stoch = state["stoch"]
        if deter.shape[0] != tokens.shape[0]:
            raise ValueError("state batch does not match tokens")
        embedded = self.embed_action(action)
        embedded = torch.where(reset[..., None], torch.zeros_like(embedded), embedded)
        deters, stochs, posts, priors = [], [], [], []
        for t in range(tokens.shape[1]):
            step_reset = reset[:, t]
            deter = torch.where(step_reset[:, None], torch.zeros_like(deter), deter)
            stoch = torch.where(step_reset[:, None, None], torch.zeros_like(stoch), stoch)
            deter = self.core(deter, stoch, embedded[:, t])
            post = self.posterior_logits(deter, tokens[:, t])
            stoch = sample_straight_through(post, self.unimix)
            prior = self.prior_logits(deter)
            deters.append(deter)
            stochs.append(stoch)
            posts.append(post)
            priors.append(prior)
        deter_seq = torch.stack(deters, dim=1)
        stoch_seq = torch.stack(stochs, dim=1)
        return RSSMOutput(
            deter=deter_seq,
            stoch=stoch_seq,
            posterior_logits=torch.stack(posts, dim=1),
            prior_logits=torch.stack(priors, dim=1),
            state={"deter": deter, "stoch": stoch},
        )

    def imagine(
        self,
        state: dict[str, torch.Tensor],
        action: dict[str, torch.Tensor],
    ) -> RSSMOutput:
        """Prior rollout. Actions include a time dimension and are not reset.

        `posterior_logits` is the same tensor as `prior_logits`: every latent
        in this rollout is sampled from the prior.
        """
        embedded = self.embed_action(action)
        horizon = embedded.shape[1]
        deter, stoch = state["deter"], state["stoch"]
        deters, stochs, priors = [], [], []
        for t in range(horizon):
            deter = self.core(deter, stoch, embedded[:, t])
            prior = self.prior_logits(deter)
            stoch = sample_straight_through(prior, self.unimix)
            deters.append(deter)
            stochs.append(stoch)
            priors.append(prior)
        prior_seq = torch.stack(priors, dim=1)
        return RSSMOutput(
            deter=torch.stack(deters, dim=1),
            stoch=torch.stack(stochs, dim=1),
            posterior_logits=prior_seq,
            prior_logits=prior_seq,
            state={"deter": deter, "stoch": stoch},
        )


class Decoder(nn.Module):
    """Reconstruct images and vectors from the RSSM feature.

    Vector heads read `concat(stoch, deter)` through an MLP. Image heads use
    the block-linear spatial projection of the deterministic state plus a
    dense projection of the stochastic state, then nearest-upsample convs.
    Image outputs are sigmoid probabilities in `[0, 1]` (the MSE mean, i.e.
    the observation divided by 255). Continuous vectors are predicted in
    symlog space when `config.symlog` is set.
    """

    def __init__(self, obs_space: dict[str, Space], config: Config):
        super().__init__()
        self.veckeys = sorted(k for k, s in obs_space.items() if len(s.shape) <= 2)
        self.imgkeys = sorted(k for k, s in obs_space.items() if len(s.shape) == 3)
        self.obs_space = obs_space
        self.depths = tuple(config.depth * m for m in config.mults)
        self.act_name = config.act
        self.symlog = config.symlog
        self.outer = config.outer
        self.strided = config.strided
        self.bspace = config.bspace
        self.deter = config.deter
        self.stoch_dim = config.stoch * config.classes
        self.feat_dim = self.stoch_dim + config.deter
        self.n_layers = config.dec_layers
        self.units = config.units

        if self.veckeys:
            self.mlp = MLP(
                self.feat_dim,
                config.dec_layers,
                config.units,
                act=config.act,
                norm=config.norm,
            )
            outputs = {}
            spaces = {}
            for key in self.veckeys:
                space = obs_space[key]
                spaces[key] = space
                if space.discrete:
                    outputs[key] = "categorical"
                else:
                    outputs[key] = "symlog_mse" if config.symlog else "mse"
            self.vec = DictHead(
                self.mlp.out_features,
                spaces,
                outputs,
                outscale=config.dec_outscale,
            )

        self.imgres: tuple[int, int] | None = None
        self.minres: tuple[int, int] | None = None
        if self.imgkeys:
            res = obs_space[self.imgkeys[0]].shape[:-1]
            for key in self.imgkeys:
                if obs_space[key].shape[:-1] != res:
                    raise ValueError(f"{key} resolution does not match {res}")
            self.imgres = (int(res[0]), int(res[1]))
            self.imgdep = sum(obs_space[k].shape[-1] for k in self.imgkeys)
            factor = _downsample_factor(len(self.depths), config.outer)
            if self.imgres[0] % factor or self.imgres[1] % factor:
                raise ValueError(f"image {self.imgres} is not divisible by {factor}")
            self.minres = (self.imgres[0] // factor, self.imgres[1] // factor)
            if not (3 <= self.minres[0] <= 16 and 3 <= self.minres[1] <= 16):
                raise ValueError(f"bottleneck resolution {self.minres} is outside [3, 16]")
            channels = self.depths[-1]
            if config.bspace:
                if config.deter % config.bspace or channels % config.bspace:
                    raise ValueError("bspace must divide deter and the bottleneck depth")
                units = self.minres[0] * self.minres[1] * channels
                self.sp0 = BlockLinear(config.deter, units, config.bspace)
                self.sp1 = Linear(self.stoch_dim, 2 * config.units)
                self.sp1norm = Norm(2 * config.units, config.norm)
                self.sp2 = Linear(2 * config.units, (self.minres[0], self.minres[1], channels))
                self.spnorm = Norm(channels, config.norm)
            else:
                self.space = Linear(
                    self.feat_dim, (self.minres[0], self.minres[1], channels)
                )
                self.spacenorm = Norm(channels, config.norm)
            in_ch = channels
            for i, depth in reversed(list(enumerate(self.depths[:-1]))):
                transp = config.strided
                stride = 2 if transp else 1
                self.add_module(
                    f"conv{i}",
                    Conv2D(in_ch, depth, config.kernel, stride, transp=transp),
                )
                self.add_module(f"conv{i}norm", Norm(depth, config.norm))
                in_ch = depth
            if config.outer:
                self.imgout = Conv2D(
                    in_ch, self.imgdep, config.kernel, 1, outscale=config.dec_outscale
                )
            elif config.strided:
                self.imgout = Conv2D(
                    in_ch,
                    self.imgdep,
                    config.kernel,
                    2,
                    transp=True,
                    outscale=config.dec_outscale,
                )
            else:
                self.imgout = Conv2D(
                    in_ch, self.imgdep, config.kernel, 1, outscale=config.dec_outscale
                )

    def forward(self, deter: torch.Tensor, stoch: torch.Tensor) -> dict[str, torch.Tensor]:
        batch = deter.shape[:-1]
        stoch_flat = stoch.reshape(*batch, -1)
        recons: dict[str, torch.Tensor] = {}
        if self.veckeys:
            inp = torch.cat([stoch_flat, deter], dim=-1)
            hidden = self.mlp(inp)
            for key, head in self.vec.items():
                recons[key] = head(hidden).pred
        if self.imgkeys:
            assert self.minres is not None
            flat_deter = deter.reshape(-1, self.deter)
            flat_stoch = stoch_flat.reshape(-1, self.stoch_dim)
            if self.bspace:
                height, width = self.minres
                groups = self.bspace
                x0 = self.sp0(flat_deter)
                channels = self.depths[-1] // groups
                x0 = x0.reshape(-1, groups, height, width, channels)
                x0 = x0.permute(0, 2, 3, 1, 4).reshape(-1, height, width, groups * channels)
                x1 = apply_act(self.act_name, self.sp1norm(self.sp1(flat_stoch)))
                x1 = self.sp2(x1)
                x = apply_act(self.act_name, self.spnorm(x0 + x1))
            else:
                inp = torch.cat([flat_stoch, flat_deter], dim=-1)
                x = apply_act(self.act_name, self.spacenorm(self.space(inp)))
            for i, _depth in reversed(list(enumerate(self.depths[:-1]))):
                if not self.strided:
                    x = repeat_upsample2d_nhwc(x)
                x = getattr(self, f"conv{i}")(x)
                x = apply_act(self.act_name, getattr(self, f"conv{i}norm")(x))
            if not self.outer and not self.strided:
                x = repeat_upsample2d_nhwc(x)
            x = torch.sigmoid(self.imgout(x))
            x = x.reshape(*batch, *x.shape[1:])
            sizes = [self.obs_space[k].shape[-1] for k in self.imgkeys]
            for key, piece in zip(self.imgkeys, x.split(sizes, dim=-1)):
                recons[key] = piece
        return recons


def _action_dim(act_space: dict[str, Space]) -> int:
    total = 0
    for key in sorted(act_space):
        space = act_space[key]
        width = math_prod(space.shape)
        total += width * space.classes if space.discrete else width
    if total < 1:
        raise ValueError("action space is empty")
    return total


def math_prod(shape: tuple[int, ...]) -> int:
    total = 1
    for n in shape:
        total *= int(n)
    return total

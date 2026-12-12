"""Top-level DreamerV3 agent.

`Agent` owns the same pieces as `dreamerv3/agent.py` and runs them in the
same order: image/vector encoder, RSSM posterior (and the prior that the
world-model loss reads), decoder, reward, continue, actor, and critic.
`imagine` rolls the prior forward under the actor and scores reward,
continuation, and value. There is no replay buffer and no loss.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

from curiosity_rl.dreamerv3.config import Config, Space
from curiosity_rl.dreamerv3.heads import Actor, ContinueHead, Critic, RewardHead
from curiosity_rl.dreamerv3.nets import sample_straight_through
from curiosity_rl.dreamerv3.rssm import Decoder, Encoder, RSSM


@dataclass
class AgentOutput:
    tokens: torch.Tensor
    deter: torch.Tensor
    stoch: torch.Tensor
    posterior_logits: torch.Tensor
    prior_logits: torch.Tensor
    recon: dict[str, torch.Tensor]
    reward: torch.Tensor
    cont: torch.Tensor
    value: torch.Tensor
    action: dict[str, torch.Tensor]
    state: dict[str, torch.Tensor]


@dataclass
class ImagineOutput:
    deter: torch.Tensor
    stoch: torch.Tensor
    prior_logits: torch.Tensor
    action: dict[str, torch.Tensor]
    reward: torch.Tensor
    cont: torch.Tensor
    value: torch.Tensor
    state: dict[str, torch.Tensor]


def feat_tensor(deter: torch.Tensor, stoch: torch.Tensor) -> torch.Tensor:
    """Concatenate deter and flattened stoch, as the reference actor-critic does."""
    flat = stoch.reshape(*stoch.shape[:-2], -1)
    return torch.cat([deter, flat], dim=-1)


class Agent(nn.Module):
    """DreamerV3 world model, actor, and critic.

    The default config is `Config.small()` (the reference `debug` widths) so
    a bare construction is the shape the tests run. Pass `Config()` or
    `Config.size("200m")` for the published 200M default, or another
    `Config.size(...)` for the 1M–400M scale.
    """

    def __init__(
        self,
        obs_space: dict[str, Space],
        act_space: dict[str, Space],
        config: Config | None = None,
    ):
        super().__init__()
        self.config = config or Config.small()
        if self.config.winit != "trunc_normal_in":
            raise NotImplementedError(self.config.winit)
        self.obs_space = obs_space
        self.act_space = act_space
        self.encoder = Encoder(obs_space, self.config)
        self.rssm = RSSM(act_space, self.encoder.token_dim, self.config)
        self.decoder = Decoder(obs_space, self.config)
        feat_dim = self.config.deter + self.config.stoch * self.config.classes
        self.reward = RewardHead(feat_dim, self.config)
        self.cont = ContinueHead(feat_dim, self.config)
        self.actor = Actor(feat_dim, act_space, self.config)
        self.critic = Critic(feat_dim, self.config)

    def initial_state(self, batch_size: int, *, device=None, dtype=None):
        return self.rssm.initial(batch_size, device=device, dtype=dtype)

    def forward(
        self,
        obs: dict[str, torch.Tensor],
        prevact: dict[str, torch.Tensor],
        is_first: torch.Tensor,
        state: dict[str, torch.Tensor] | None = None,
    ) -> AgentOutput:
        """Sequence forward: encode, posterior and prior, decode, all heads.

        `prevact` is the action that led into each latent, shaped like a
        training batch `(batch, time, ...)`. `is_first` zeros the RSSM state
        on episode boundaries.
        """
        tokens = self.encoder(obs)
        if state is None:
            state = self.initial_state(tokens.shape[0], device=tokens.device, dtype=tokens.dtype)
        step = self.rssm.observe(state, tokens, prevact, is_first)
        recon = self.decoder(step.deter, step.stoch)
        feat = feat_tensor(step.deter, step.stoch)
        action = _samples(self.actor(feat))
        return AgentOutput(
            tokens=tokens,
            deter=step.deter,
            stoch=step.stoch,
            posterior_logits=step.posterior_logits,
            prior_logits=step.prior_logits,
            recon=recon,
            reward=self.reward(feat).pred,
            cont=self.cont(feat).pred,
            value=self.critic(feat).pred,
            action=action,
            state=step.state,
        )

    def imagine(self, state: dict[str, torch.Tensor], horizon: int) -> ImagineOutput:
        """Prior rollout of `horizon` steps under the actor."""
        if horizon < 1:
            raise ValueError(horizon)
        deter, stoch = state["deter"], state["stoch"]
        deters, stochs, priors = [], [], []
        chosen: dict[str, list[torch.Tensor]] = {key: [] for key in self.act_space}
        for _ in range(horizon):
            action = _samples(self.actor(feat_tensor(deter, stoch)))
            for key, value in action.items():
                chosen[key].append(value)
            deter, stoch, prior = self._prior_step(deter, stoch, action)
            deters.append(deter)
            stochs.append(stoch)
            priors.append(prior)
        deter_seq = torch.stack(deters, dim=1)
        stoch_seq = torch.stack(stochs, dim=1)
        feat = feat_tensor(deter_seq, stoch_seq)
        return ImagineOutput(
            deter=deter_seq,
            stoch=stoch_seq,
            prior_logits=torch.stack(priors, dim=1),
            action={key: torch.stack(value, dim=1) for key, value in chosen.items()},
            reward=self.reward(feat).pred,
            cont=self.cont(feat).pred,
            value=self.critic(feat).pred,
            state={"deter": deter, "stoch": stoch},
        )

    def _prior_step(self, deter, stoch, action):
        embedded = self.rssm.embed_action(action)
        deter = self.rssm.core(deter, stoch, embedded)
        logits = self.rssm.prior_logits(deter)
        stoch = sample_straight_through(logits, self.rssm.unimix)
        return deter, stoch, logits


def _samples(head_out: dict) -> dict[str, torch.Tensor]:
    actions = {}
    for key, dist in head_out.items():
        actions[key] = dist.sample if dist.sample is not None else dist.pred
    return actions

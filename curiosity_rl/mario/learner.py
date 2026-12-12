"""Curiosity learner on the existing DreamerV3 agent.

The world model still minimizes image reconstruction, dynamics KL, reward,
and continuation. The reward target is the detached per-step reconstruction
error, so the actor and critic maximize the same error through imagination.
Visited pictures the decoder already explains stop being worth seeking.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from curiosity_rl.dreamerv3.agent import Agent, feat_tensor
from curiosity_rl.dreamerv3.config import Config, Space
from curiosity_rl.dreamerv3.nets import sample_straight_through
from curiosity_rl.mario.env import ACTIONS, IMAGE_SIZE


def select_device(device: str | torch.device | None = None) -> torch.device:
    """MPS on Apple Silicon, CUDA on NVIDIA, otherwise CPU.

    An explicit device overrides detection so tests can force CPU.
    """
    if device is not None:
        return torch.device(device)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def twohot_targets(values: torch.Tensor, bins: torch.Tensor) -> torch.Tensor:
    """Soft two-hot encoding of `values` onto `bins` (DreamerV3)."""
    bins = bins.to(device=values.device, dtype=torch.float32)
    values = values.float()
    below = (bins <= values[..., None]).to(torch.long).sum(-1) - 1
    below = below.clamp(0, bins.numel() - 2)
    above = below + 1
    span = (bins[above] - bins[below]).clamp_min(1e-6)
    weight = ((values - bins[below]) / span).clamp(0, 1)
    target = torch.zeros(*values.shape, bins.numel(), device=values.device, dtype=torch.float32)
    target.scatter_(-1, below.unsqueeze(-1), (1.0 - weight).unsqueeze(-1))
    target.scatter_add_(-1, above.unsqueeze(-1), weight.unsqueeze(-1))
    return target


def twohot_loss(logits: torch.Tensor, target: torch.Tensor, bins: torch.Tensor) -> torch.Tensor:
    encoded = twohot_targets(target, bins)
    log_probs = torch.log_softmax(logits.float(), dim=-1)
    return -(encoded * log_probs).sum(-1)


def categorical_kl(posterior: torch.Tensor, prior: torch.Tensor, unimix: float) -> torch.Tensor:
    """KL over the stochastic groups. Both arguments are logits."""
    classes = posterior.shape[-1]

    def probs(logits: torch.Tensor) -> torch.Tensor:
        mixed = torch.softmax(logits.float(), dim=-1)
        if unimix:
            mixed = (1.0 - unimix) * mixed + unimix / classes
        return mixed

    post = probs(posterior)
    pri = probs(prior)
    return (post * (post.clamp_min(1e-8).log() - pri.clamp_min(1e-8).log())).sum(dim=(-1, -2))


class CuriosityLearner:
    """Online actor plus a learner update. The agent modules are not rewritten."""

    def __init__(
        self,
        config: Config | None = None,
        *,
        lr: float = 1e-4,
        horizon: int = 8,
        gamma: float = 0.997,
        lam: float = 0.95,
        entropy: float = 1e-2,
        reward_scale: float = 10.0,
        device: str | torch.device | None = None,
    ):
        self.config = config or Config.small()
        self.horizon = horizon
        self.gamma = gamma
        self.lam = lam
        self.entropy = entropy
        self.reward_scale = reward_scale
        self.device = select_device(device)
        self.obs_space = {
            "image": Space(shape=(IMAGE_SIZE, IMAGE_SIZE, 3), dtype="uint8", low=0, high=255)
        }
        self.act_space = {
            "action": Space(shape=(), dtype="int64", low=0, high=len(ACTIONS))
        }
        self.agent = Agent(self.obs_space, self.act_space, self.config).to(self.device)
        self.opt = torch.optim.Adam(self.agent.parameters(), lr=lr)

    def act(
        self,
        image: torch.Tensor | "object",
        prev_action: int,
        is_first: bool,
        state: dict[str, torch.Tensor] | None,
    ) -> tuple[int, dict[str, torch.Tensor]]:
        """Pick one discrete action. `image` is uint8 HWC."""
        if not isinstance(image, torch.Tensor):
            image = torch.from_numpy(image)
        obs = {"image": image.to(self.device).view(1, 1, IMAGE_SIZE, IMAGE_SIZE, 3)}
        # (batch, time). The action space shape is scalar, so this is not (1, 1, 1).
        prev = torch.tensor([[prev_action]], dtype=torch.long, device=self.device)
        reset = torch.tensor([[is_first]], dtype=torch.bool, device=self.device)
        if state is not None:
            state = {key: value.to(self.device) for key, value in state.items()}
        with torch.no_grad():
            out = self.agent(obs, {"action": prev}, reset, state)
        action = int(out.action["action"][0, 0].item())
        carry = {key: value.detach() for key, value in out.state.items()}
        return action, carry

    def update(self, batch: dict[str, torch.Tensor]) -> dict[str, float]:
        """One gradient step. Reconstruction error is the reward target."""
        image = batch["image"].to(self.device)
        prev = batch["prev_action"].to(self.device)
        is_first = batch["is_first"].to(self.device)
        is_terminal = batch["is_terminal"].to(self.device)
        batch_size = image.shape[0]
        agent = self.agent
        tokens = agent.encoder({"image": image})
        observed = agent.rssm.observe(
            agent.initial_state(batch_size, device=self.device),
            tokens,
            {"action": prev},
            is_first,
        )
        recon = agent.decoder(observed.deter, observed.stoch)["image"]
        target = image.float() / 255.0
        # Per-step mean squared error. This is both the decoder loss and,
        # detached, the intrinsic reward the policy is asked to seek.
        error = (recon - target).pow(2).mean(dim=(-3, -2, -1))
        reward_target = error.detach() * self.reward_scale
        feat = feat_tensor(observed.deter, observed.stoch)
        reward_head = agent.reward(feat)
        cont_head = agent.cont(feat)
        reward_loss = twohot_loss(reward_head.logits, reward_target, agent.reward.head.bins)
        cont_target = (~is_terminal).to(cont_head.logits.dtype)
        cont_loss = F.binary_cross_entropy_with_logits(cont_head.logits, cont_target)
        kl = categorical_kl(observed.posterior_logits, observed.prior_logits, agent.rssm.unimix)
        free = agent.rssm.free_nats
        dyn = (categorical_kl(observed.posterior_logits.detach(), observed.prior_logits, agent.rssm.unimix) - free).clamp_min(0)
        rep = (categorical_kl(observed.posterior_logits, observed.prior_logits.detach(), agent.rssm.unimix) - free).clamp_min(0)
        recon_loss = error.mean()
        model_loss = recon_loss + 0.5 * dyn.mean() + 0.5 * rep.mean() + reward_loss.mean() + cont_loss.mean()

        actor_loss, value_loss, entropy = self._imagine(observed.deter, observed.stoch)
        loss = model_loss + actor_loss + value_loss
        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(agent.parameters(), 100.0)
        self.opt.step()
        return {
            "loss": float(loss.detach()),
            "recon": float(recon_loss.detach()),
            "kl": float(kl.mean().detach()),
            "reward": float(reward_loss.mean().detach()),
            "cont": float(cont_loss.mean().detach()),
            "actor": float(actor_loss.detach()),
            "value": float(value_loss.detach()),
            "entropy": float(entropy.detach()),
            "intrinsic": float(reward_target.mean().detach()),
        }

    def _imagine(self, deter: torch.Tensor, stoch: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Prior rollout. Dynamics are stopped so only actor and critic train here."""
        # Every real latent is a start state. Flatten batch and time.
        deter = deter.detach().reshape(-1, deter.shape[-1])
        stoch = stoch.detach().reshape(-1, stoch.shape[-2], stoch.shape[-1])
        logps = []
        ents = []
        rewards = []
        conts = []
        values = []
        value_logits = []
        agent = self.agent
        for _ in range(self.horizon):
            feat = feat_tensor(deter, stoch)
            dist = agent.actor(feat)["action"]
            sample = dist.sample
            log_probs = torch.log_softmax(dist.logits.float(), dim=-1)
            chosen = log_probs.gather(-1, sample.unsqueeze(-1)).squeeze(-1)
            entropy = -(log_probs.exp() * log_probs).sum(-1)
            value_head = agent.critic(feat)
            logps.append(chosen)
            ents.append(entropy)
            values.append(value_head.pred)
            value_logits.append(value_head.logits)
            with torch.no_grad():
                embedded = agent.rssm.embed_action({"action": sample})
                deter = agent.rssm.core(deter, stoch, embedded)
                prior = agent.rssm.prior_logits(deter)
                stoch = sample_straight_through(prior, agent.rssm.unimix).detach()
            arrived = feat_tensor(deter, stoch)
            rewards.append(agent.reward(arrived).pred.detach())
            conts.append(agent.cont(arrived).pred.detach())
        with torch.no_grad():
            bootstrap = agent.critic(feat_tensor(deter, stoch)).pred
        ret = bootstrap
        returns = []
        for t in reversed(range(self.horizon)):
            nxt = values[t + 1].detach() if t + 1 < self.horizon else bootstrap
            discount = self.gamma * conts[t]
            ret = rewards[t] + discount * ((1.0 - self.lam) * nxt + self.lam * ret)
            returns.append(ret)
        returns.reverse()
        ret_seq = torch.stack(returns, dim=1)
        value_seq = torch.stack(values, dim=1)
        logit_seq = torch.stack(value_logits, dim=1)
        logp = torch.stack(logps, dim=1)
        ent = torch.stack(ents, dim=1)
        advantage = (ret_seq - value_seq.detach())
        actor_loss = -(logp * advantage.detach()).mean() - self.entropy * ent.mean()
        value_loss = twohot_loss(logit_seq, ret_seq.detach(), agent.critic.head.bins).mean()
        return actor_loss, value_loss, ent.mean().detach()

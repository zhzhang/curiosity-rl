"""Curiosity learner on the existing DreamerV3 agent.

The world model still minimizes image reconstruction, dynamics KL, reward,
and continuation. The reward target is the detached per-step reconstruction
error, so the actor and critic maximize the same error through imagination.
Visited pictures the decoder already explains stop being worth seeking.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from curiosity_rl.dreamerv3.agent import Agent, feat_tensor
from curiosity_rl.dreamerv3.config import Config, Space
from curiosity_rl.dreamerv3.nets import sample_straight_through
from curiosity_rl.mario.env import IMAGE_SIZE, POLICY_BUTTONS, pack_policy, policy_bits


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


def _button_logp(dist) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-button log-prob and entropy of independent categoricals.

    Both tensors keep the button axis. Summing that axis is the joint
    log-prob and the joint entropy.
    """
    log_probs = torch.log_softmax(dist.logits.float(), dim=-1)
    chosen = log_probs.gather(-1, dist.sample.long().unsqueeze(-1)).squeeze(-1)
    entropy = -(log_probs.exp() * log_probs).sum(dim=-1)
    return chosen, entropy


class LaProp(torch.optim.Optimizer):
    """LaProp with adaptive gradient clipping, the DreamerV3 optimizer.

    The second moment is an RMS average of the clipped gradient. Momentum is
    then applied to ``grad / (sqrt(v) + eps)``. Each parameter tensor is
    scaled so its gradient norm stays within ``agc`` times ``max(pmin, ||p||)``.
    The learning rate warms up linearly over ``warmup`` steps.
    """

    def __init__(
        self,
        params,
        lr: float = 4e-5,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-20,
        agc: float = 0.3,
        pmin: float = 1e-3,
        warmup: int = 1000,
    ):
        super().__init__(
            params,
            dict(lr=lr, betas=betas, eps=eps, agc=agc, pmin=pmin, warmup=warmup),
        )
        self._updates = 0

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        self._updates += 1
        for group in self.param_groups:
            warmup = int(group["warmup"])
            scale = 1.0 if warmup <= 0 else min(1.0, self._updates / warmup)
            lr = group["lr"] * scale
            beta1, beta2 = group["betas"]
            eps = group["eps"]
            for param in group["params"]:
                if param.grad is None:
                    continue
                grad = param.grad
                if grad.is_sparse:
                    raise RuntimeError("LaProp does not support sparse gradients")
                if group["agc"] > 0 and grad.ndim >= 2:
                    gnorm = grad.norm()
                    pnorm = param.norm().clamp_min(group["pmin"])
                    limit = group["agc"] * pnorm
                    factor = (limit / gnorm.clamp_min(1e-6)).clamp(max=1.0)
                    grad = grad * factor
                state = self.state[param]
                if not state:
                    state["m"] = torch.zeros_like(param)
                    state["v"] = torch.zeros_like(param)
                moment = state["m"]
                second = state["v"]
                second.mul_(beta2).addcmul_(grad, grad, value=1.0 - beta2)
                adapted = grad / (second.sqrt() + eps)
                moment.mul_(beta1).add_(adapted, alpha=1.0 - beta1)
                param.add_(moment, alpha=-lr)
        return loss


def categorical_kl_groups(posterior: torch.Tensor, prior: torch.Tensor, unimix: float) -> torch.Tensor:
    """KL of each stochastic group. Both arguments are logits.

    The class axis is summed. The remaining last axis is one value per group,
    and those values add up to `categorical_kl`.
    """
    classes = posterior.shape[-1]

    def probs(logits: torch.Tensor) -> torch.Tensor:
        mixed = torch.softmax(logits.float(), dim=-1)
        if unimix:
            mixed = (1.0 - unimix) * mixed + unimix / classes
        return mixed

    post = probs(posterior)
    pri = probs(prior)
    return (post * (post.clamp_min(1e-8).log() - pri.clamp_min(1e-8).log())).sum(dim=-1)


def categorical_kl(posterior: torch.Tensor, prior: torch.Tensor, unimix: float) -> torch.Tensor:
    """KL over the stochastic groups. Both arguments are logits."""
    return categorical_kl_groups(posterior, prior, unimix).sum(dim=-1)


def clipped_kl_parts(groups: torch.Tensor, free: float, scale: float) -> torch.Tensor:
    """Share of the free-nat-clipped KL that each stochastic group accounts for.

    `groups` has shape `[..., groups]` and is already detached. The clipped
    value at each step is `max(0, sum(groups) - free)`. Each group receives
    that much in proportion to its own KL, then the shares are averaged and
    multiplied by `scale`. The returned vector sums to the scalar KL term
    that enters the loss.
    """
    per = groups.sum(dim=-1)
    clipped = (per - free).clamp_min(0)
    share = groups / per.clamp_min(1e-8).unsqueeze(-1) * clipped.unsqueeze(-1)
    share = torch.where((per > 0).unsqueeze(-1), share, torch.zeros_like(share))
    reduce = tuple(range(share.ndim - 1))
    return scale * share.mean(dim=reduce)


def _float_list(values: torch.Tensor) -> list[float]:
    return [float(item) for item in values.detach().flatten().cpu().tolist()]


class CuriosityLearner:
    """Online actor plus a learner update. The agent modules are not rewritten."""

    def __init__(
        self,
        config: Config | None = None,
        *,
        lr: float = 4e-5,
        horizon: int = 15,
        gamma: float = 0.997,
        lam: float = 0.95,
        entropy: float = 3e-4,
        reward_scale: float = 10.0,
        dyn_scale: float = 1.0,
        rep_scale: float = 0.1,
        warmup: int = 1000,
        device: str | torch.device | None = None,
    ):
        self.config = config or Config.small()
        self.horizon = horizon
        self.gamma = gamma
        self.lam = lam
        self.entropy = entropy
        self.reward_scale = reward_scale
        self.dyn_scale = dyn_scale
        self.rep_scale = rep_scale
        self.device = select_device(device)
        self.obs_space = {
            "image": Space(shape=(IMAGE_SIZE, IMAGE_SIZE, 3), dtype="uint8", low=0, high=255)
        }
        # One binary categorical per gameplay button. Select and Start are
        # not outputs; the title inject sends Start without asking the net.
        self.act_space = {
            "buttons": Space(shape=(len(POLICY_BUTTONS),), dtype="int64", low=0, high=2)
        }
        self.agent = Agent(self.obs_space, self.act_space, self.config).to(self.device)
        self.opt = LaProp(self.agent.parameters(), lr=lr, warmup=warmup)

    def act(
        self,
        image: torch.Tensor | np.ndarray,
        prev_action: int | np.ndarray,
        is_first: bool | np.ndarray,
        state: dict[str, torch.Tensor] | None,
    ) -> tuple[int | np.ndarray, dict[str, torch.Tensor], np.ndarray]:
        """Sample one 0/1 choice per gameplay button.

        `image` is uint8 HWC, or a batch NHWC. A batch returns a report array
        and a reconstruction stack; one image returns a single report and one
        picture. `is_first` zeros that row of the RSSM carry, so a reset in
        one environment leaves the others in place. A tall jump is several
        steps in a row whose A bit stays set.
        """
        if not isinstance(image, torch.Tensor):
            image = torch.from_numpy(np.ascontiguousarray(image))
        single = image.ndim == 3
        if single:
            image = image.unsqueeze(0)
        if image.ndim != 4 or tuple(image.shape[-3:]) != (IMAGE_SIZE, IMAGE_SIZE, 3):
            raise ValueError(f"expected HWC or NHWC uint8 image, got {tuple(image.shape)}")
        if isinstance(prev_action, torch.Tensor):
            prev_action = prev_action.detach().cpu().numpy()
        if isinstance(is_first, torch.Tensor):
            is_first = is_first.detach().cpu().numpy()
        if single:
            prev_action = np.array([int(prev_action)], dtype=np.int64)
            is_first = np.array([bool(is_first)])
        else:
            prev_action = np.asarray(prev_action, dtype=np.int64).reshape(-1)
            is_first = np.asarray(is_first, dtype=bool).reshape(-1)
        count = int(image.shape[0])
        if prev_action.shape[0] != count or is_first.shape[0] != count:
            raise ValueError("prev_action and is_first must match the image batch")
        obs = {"image": image.to(self.device).reshape(count, 1, IMAGE_SIZE, IMAGE_SIZE, 3)}
        bits = np.stack([policy_bits(int(action)) for action in prev_action])
        prev = torch.from_numpy(bits).to(self.device).reshape(count, 1, -1)
        reset = torch.from_numpy(np.ascontiguousarray(is_first)).to(self.device).reshape(count, 1)
        if state is not None:
            state = {key: value.to(self.device) for key, value in state.items()}
        with torch.no_grad():
            out = self.agent(obs, {"buttons": prev}, reset, state)
        reports = [pack_policy(out.action["buttons"][index, 0].tolist()) for index in range(count)]
        picture = out.recon["image"][:, 0].detach().clamp(0, 1).mul(255).round()
        recon = picture.to(dtype=torch.uint8).cpu().numpy()
        carry = {key: value.detach() for key, value in out.state.items()}
        if single:
            return reports[0], carry, recon[0]
        return np.asarray(reports, dtype=np.int64), carry, recon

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
            {"buttons": prev},
            is_first,
        )
        recon = agent.decoder(observed.deter, observed.stoch)["image"]
        target = image.float() / 255.0
        # Per-step mean squared error. This is both the decoder loss and,
        # detached, the intrinsic reward the policy is asked to seek.
        # Each channel's share is its squared error divided by three, so the
        # three shares sum to this loss.
        squared = (recon - target).pow(2)
        per_channel = squared.mean(dim=(-3, -2))
        error = per_channel.mean(dim=-1)
        reward_target = error.detach() * self.reward_scale
        feat = feat_tensor(observed.deter, observed.stoch)
        reward_head = agent.reward(feat)
        cont_head = agent.cont(feat)
        reward_loss = twohot_loss(reward_head.logits, reward_target, agent.reward.head.bins)
        cont_target = (~is_terminal).to(cont_head.logits.dtype)
        cont_loss = F.binary_cross_entropy_with_logits(cont_head.logits, cont_target)
        free = agent.rssm.free_nats
        # Dynamics stops the posterior. Representation stops the prior.
        # The forward KL is the same; the two terms differ by scale.
        dyn_groups = categorical_kl_groups(
            observed.posterior_logits.detach(), observed.prior_logits, agent.rssm.unimix
        )
        rep_groups = categorical_kl_groups(
            observed.posterior_logits, observed.prior_logits.detach(), agent.rssm.unimix
        )
        dyn_loss = self.dyn_scale * (dyn_groups.sum(dim=-1) - free).clamp_min(0).mean()
        rep_loss = self.rep_scale * (rep_groups.sum(dim=-1) - free).clamp_min(0).mean()
        recon_loss = error.mean()
        reward_term = reward_loss.mean()
        cont_term = cont_loss.mean()
        model_loss = recon_loss + dyn_loss + rep_loss + reward_term + cont_term

        actor_loss, value_loss, entropy, actor_buttons, policy_buttons, entropy_buttons = self._imagine(
            observed.deter, observed.stoch
        )
        loss = model_loss + actor_loss + value_loss
        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        self.opt.step()
        with torch.no_grad():
            kl_groups = categorical_kl_groups(
                observed.posterior_logits, observed.prior_logits, agent.rssm.unimix
            ).mean(dim=(0, 1))
            channel_parts = per_channel.detach().mean(dim=(0, 1)) / per_channel.shape[-1]
            dyn_parts = clipped_kl_parts(dyn_groups.detach(), free, self.dyn_scale)
            rep_parts = clipped_kl_parts(rep_groups.detach(), free, self.rep_scale)
        return {
            "loss": float(loss.detach()),
            "model": float(model_loss.detach()),
            "recon": float(recon_loss.detach()),
            "dyn": float(dyn_loss.detach()),
            "rep": float(rep_loss.detach()),
            "kl": float(kl_groups.sum()),
            "reward": float(reward_term.detach()),
            "cont": float(cont_term.detach()),
            "actor": float(actor_loss.detach()),
            "actor_policy": float(policy_buttons.sum()),
            "actor_entropy": float(entropy_buttons.sum()),
            "value": float(value_loss.detach()),
            "entropy": float(entropy.detach()),
            "intrinsic": float(reward_target.mean().detach()),
            "recon_channels": _float_list(channel_parts),
            "dyn_groups": _float_list(dyn_parts),
            "rep_groups": _float_list(rep_parts),
            "kl_groups": _float_list(kl_groups),
            "actor_buttons": _float_list(actor_buttons),
            "actor_policy_buttons": _float_list(policy_buttons),
            "actor_entropy_buttons": _float_list(entropy_buttons),
        }

    def _imagine(
        self, deter: torch.Tensor, stoch: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Prior rollout. Dynamics are stopped so only actor and critic train here.

        The last three tensors are detached per-button actor parts: the full
        button loss, the policy term, and the entropy bonus. Each sums over
        buttons to its scalar.
        """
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
            dist = agent.actor(feat)["buttons"]
            logp, entropy = _button_logp(dist)
            value_head = agent.critic(feat)
            logps.append(logp)
            ents.append(entropy)
            values.append(value_head.pred)
            value_logits.append(value_head.logits)
            with torch.no_grad():
                embedded = agent.rssm.embed_action({"buttons": dist.sample})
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
        advantage = ret_seq - value_seq.detach()
        # Mean over the rollout, keep the button axis, then sum. That sum is
        # the same actor loss as averaging the joint log-prob.
        policy_buttons = -(logp * advantage.detach().unsqueeze(-1)).mean(dim=(0, 1))
        entropy_buttons = -self.entropy * ent.mean(dim=(0, 1))
        actor_buttons = policy_buttons + entropy_buttons
        actor_loss = actor_buttons.sum()
        value_loss = twohot_loss(logit_seq, ret_seq.detach(), agent.critic.head.bins).mean()
        joint_entropy = ent.sum(dim=-1).mean().detach()
        return (
            actor_loss,
            value_loss,
            joint_entropy,
            actor_buttons.detach(),
            policy_buttons.detach(),
            entropy_buttons.detach(),
        )

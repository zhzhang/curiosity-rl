"""Forward passes at the reference debug (small) shapes.

Batch and time come from the `debug` block in dreamerv3/configs.yaml
(8 and 10). Image (64, 64, 3) and vector (7,) are the dummy environment's
sensory observations. The network widths are `Config.small()`, the same
debug overrides. A second pass uses the published 1M widths.
"""

import torch

from curiosity_rl.dreamerv3 import Agent, Config, Space

BATCH = 8
TIME = 10
IMAGE = (64, 64, 3)
VECTOR = 7
DISC_CLASSES = 5
CONT_DIM = 6


def obs_space():
    return {
        "image": Space(shape=IMAGE, dtype="uint8"),
        "vector": Space(shape=(VECTOR,), dtype="float32"),
    }


def act_space():
    return {
        "act_cont": Space(shape=(CONT_DIM,), dtype="float32"),
        "act_disc": Space(shape=(), dtype="int64", low=0, high=DISC_CLASSES),
    }


def batch(batch_size=BATCH, time=TIME, seed=0):
    torch.manual_seed(seed)
    vector = torch.randn(batch_size, time, VECTOR)
    vector[0, 0, 0] = 1.0e6
    obs = {
        "image": torch.randint(0, 256, (batch_size, time, *IMAGE), dtype=torch.uint8),
        "vector": vector,
    }
    prevact = {
        "act_disc": torch.randint(0, DISC_CLASSES, (batch_size, time)),
        "act_cont": torch.randn(batch_size, time, CONT_DIM) * 3,
    }
    is_first = torch.zeros(batch_size, time, dtype=torch.bool)
    is_first[:, 0] = True
    return obs, prevact, is_first


def test_published_and_small_widths():
    published = Config()
    assert (published.deter, published.hidden, published.stoch, published.classes) == (
        8192,
        1024,
        32,
        64,
    )
    assert published.depth == 64 and published.units == 1024 and published.blocks == 8
    assert published.bins == 255
    assert published.rew_outscale == 0.0 and published.value_outscale == 0.0
    assert published.policy_outscale == 0.01
    assert published.mults == (2, 3, 4, 4) and published.kernel == 5
    assert published.imglayers == 2 and published.obslayers == 1 and published.dynlayers == 1

    small = Config.size("1m")
    assert (small.deter, small.hidden, small.classes, small.depth, small.units) == (
        512,
        64,
        4,
        4,
        64,
    )
    assert small.stoch == 32 and small.blocks == 8 and small.bspace == 8

    debug = Config.small()
    assert (debug.deter, debug.hidden, debug.stoch, debug.classes, debug.blocks) == (
        8,
        3,
        2,
        4,
        4,
    )
    assert debug.depth == 2 and debug.units == 8 and debug.bins == 5
    assert debug.enc_layers == debug.policy_layers == debug.value_layers == 1
    # These keys are not `layers` or `blocks`, so debug leaves them alone.
    assert debug.imglayers == 2 and debug.obslayers == 1 and debug.dynlayers == 1
    assert debug.bspace == 8


def test_small_module_wiring():
    torch.manual_seed(0)
    config = Config.small()
    agent = Agent(obs_space(), act_space(), config)
    factor = 2 ** len(config.mults)
    min_hw = IMAGE[0] // factor
    cnn_dim = min_hw * min_hw * config.depth * config.mults[-1]
    assert agent.encoder.token_dim == cnn_dim + config.units
    assert agent.encoder.cnn0.kernel.shape == (config.depth * config.mults[0], 3, 5, 5)
    assert agent.encoder.cnn3.kernel.shape[0] == config.depth * config.mults[-1]

    assert agent.rssm.dynin0.kernel.shape == (config.deter, config.hidden)
    assert agent.rssm.dynin1.kernel.shape == (config.stoch * config.classes, config.hidden)
    assert agent.rssm.dynin2.kernel.shape == (DISC_CLASSES + CONT_DIM, config.hidden)
    core_in = config.deter + config.blocks * 3 * config.hidden
    assert agent.rssm.dynhid0.kernel.shape == (
        config.blocks,
        core_in // config.blocks,
        config.deter // config.blocks,
    )
    assert agent.rssm.dyngru.kernel.shape == (
        config.blocks,
        config.deter // config.blocks,
        3 * config.deter // config.blocks,
    )
    assert agent.rssm.obslogit.kernel.shape == (config.hidden, config.stoch * config.classes)
    assert agent.rssm.prior0.kernel.shape == (config.deter, config.hidden)
    assert agent.rssm.prior1.kernel.shape == (config.hidden, config.hidden)
    assert hasattr(agent.rssm, "priorlogit")

    bottleneck = min_hw * min_hw * config.depth * config.mults[-1]
    assert agent.decoder.sp0.kernel.shape == (
        config.bspace,
        config.deter // config.bspace,
        bottleneck // config.bspace,
    )
    assert agent.decoder.imgout.kernel.shape == (3, config.depth * config.mults[0], 5, 5)
    assert agent.decoder.vec.vector.pred.kernel.shape[-1] == VECTOR

    assert agent.reward.head.logits.kernel.shape[-1] == config.bins
    assert agent.critic.head.logits.kernel.shape[-1] == config.bins
    assert torch.count_nonzero(agent.reward.head.logits.kernel) == 0
    assert torch.count_nonzero(agent.critic.head.logits.kernel) == 0
    assert agent.reward.head.bins.shape == (config.bins,)
    assert agent.actor.head.act_disc.logits.kernel.shape[-1] == DISC_CLASSES
    assert agent.actor.head.act_cont.mean.kernel.shape[-1] == CONT_DIM
    assert agent.cont.head.logit.kernel.shape[-1] == 1


def test_small_forward_shapes():
    config = Config.small()
    agent = Agent(obs_space(), act_space(), config)
    obs, prevact, is_first = batch()
    out = agent(obs, prevact, is_first)

    assert out.tokens.shape == (BATCH, TIME, agent.encoder.token_dim)
    assert out.deter.shape == (BATCH, TIME, config.deter)
    assert out.stoch.shape == (BATCH, TIME, config.stoch, config.classes)
    assert out.posterior_logits.shape == out.stoch.shape
    assert out.prior_logits.shape == out.stoch.shape
    assert torch.allclose(out.stoch.sum(-1), torch.ones(BATCH, TIME, config.stoch))
    assert torch.equal(out.state["deter"], out.deter[:, -1])
    assert torch.equal(out.state["stoch"], out.stoch[:, -1])

    image = out.recon["image"]
    assert image.shape == (BATCH, TIME, *IMAGE)
    assert image.min() >= 0 and image.max() <= 1
    assert out.recon["vector"].shape == (BATCH, TIME, VECTOR)
    assert out.reward.shape == (BATCH, TIME)
    assert out.value.shape == (BATCH, TIME)
    assert torch.allclose(out.reward, torch.zeros_like(out.reward), atol=1e-5)
    assert torch.allclose(out.value, torch.zeros_like(out.value), atol=1e-5)
    assert out.cont.shape == (BATCH, TIME)
    assert out.cont.min() >= 0 and out.cont.max() <= 1
    assert out.action["act_disc"].shape == (BATCH, TIME)
    assert int(out.action["act_disc"].min()) >= 0
    assert int(out.action["act_disc"].max()) < DISC_CLASSES
    assert out.action["act_cont"].shape == (BATCH, TIME, CONT_DIM)

    feat = torch.cat([out.deter, out.stoch.reshape(BATCH, TIME, -1)], dim=-1)
    dist = agent.actor(feat)
    assert dist["act_cont"].stddev.min() >= config.minstd - 1e-5
    assert dist["act_cont"].stddev.max() <= config.maxstd + 1e-5
    assert torch.isfinite(out.tokens).all()
    assert torch.isfinite(image).all()
    assert torch.isfinite(out.recon["vector"]).all()


def test_reset_drops_state_and_action():
    config = Config.small()
    agent = Agent(obs_space(), act_space(), config)
    tokens = torch.randn(BATCH, 1, agent.encoder.token_dim)
    reset = torch.ones(BATCH, 1, dtype=torch.bool)
    keep = torch.zeros(BATCH, 1, dtype=torch.bool)
    actions = {
        "act_disc": torch.zeros(BATCH, 1, dtype=torch.long),
        "act_cont": torch.zeros(BATCH, 1, CONT_DIM),
    }
    other = {
        "act_disc": torch.full((BATCH, 1), DISC_CLASSES - 1),
        "act_cont": torch.full((BATCH, 1, CONT_DIM), 50.0),
    }
    state_a = {
        "deter": torch.randn(BATCH, config.deter),
        "stoch": torch.randn(BATCH, config.stoch, config.classes),
    }
    state_b = {
        "deter": torch.randn(BATCH, config.deter),
        "stoch": torch.randn(BATCH, config.stoch, config.classes),
    }
    left = agent.rssm.observe(state_a, tokens, actions, reset)
    right = agent.rssm.observe(state_b, tokens, other, reset)
    assert torch.allclose(left.deter, right.deter)
    assert torch.allclose(left.posterior_logits, right.posterior_logits)
    assert torch.allclose(left.prior_logits, right.prior_logits)

    carried = agent.rssm.observe(state_a, tokens, actions, keep)
    assert not torch.allclose(carried.deter, left.deter)


def test_prior_imagine_shapes():
    config = Config.small()
    agent = Agent(obs_space(), act_space(), config)
    horizon = 4
    state = agent.initial_state(BATCH)
    actions = {
        "act_disc": torch.randint(0, DISC_CLASSES, (BATCH, horizon)),
        "act_cont": torch.randn(BATCH, horizon, CONT_DIM),
    }
    rollout = agent.rssm.imagine(state, actions)
    assert rollout.deter.shape == (BATCH, horizon, config.deter)
    assert rollout.stoch.shape == (BATCH, horizon, config.stoch, config.classes)
    assert rollout.prior_logits.shape == rollout.stoch.shape
    assert torch.allclose(rollout.stoch.sum(-1), torch.ones(BATCH, horizon, config.stoch))

    imagined = agent.imagine(state, horizon)
    assert imagined.reward.shape == (BATCH, horizon)
    assert imagined.value.shape == (BATCH, horizon)
    assert imagined.cont.shape == (BATCH, horizon)
    assert imagined.action["act_disc"].shape == (BATCH, horizon)
    assert imagined.action["act_cont"].shape == (BATCH, horizon, CONT_DIM)
    assert imagined.prior_logits.shape == (BATCH, horizon, config.stoch, config.classes)


def test_backward_reaches_encoder_rssm_decoder_and_actor():
    agent = Agent(obs_space(), act_space(), Config.small())
    obs, prevact, is_first = batch()
    out = agent(obs, prevact, is_first)
    loss = out.recon["image"].sum() + out.action["act_cont"].sum() + out.posterior_logits.sum()
    loss.backward()
    grads = {
        name: param.grad
        for name, param in agent.named_parameters()
        if param.grad is not None and torch.isfinite(param.grad).all() and param.grad.abs().sum() > 0
    }
    assert any(name.startswith("encoder.cnn0") for name in grads)
    assert any(name.startswith("rssm.dynin0") for name in grads)
    assert any(name.startswith("rssm.obslogit") for name in grads)
    assert any(name.startswith("decoder.imgout") for name in grads)
    assert any(name.startswith("actor.head.act_cont") for name in grads)


def test_size1m_forward_shapes():
    config = Config.size("1m")
    agent = Agent(obs_space(), act_space(), config)
    obs, prevact, is_first = batch(batch_size=2, time=2, seed=1)
    out = agent(obs, prevact, is_first)
    assert out.deter.shape == (2, 2, config.deter)
    assert out.stoch.shape == (2, 2, config.stoch, config.classes)
    assert out.posterior_logits.shape == out.stoch.shape
    assert out.prior_logits.shape == out.stoch.shape
    assert out.recon["image"].shape == (2, 2, *IMAGE)
    assert out.recon["vector"].shape == (2, 2, VECTOR)
    assert out.reward.shape == (2, 2)
    assert out.value.shape == (2, 2)
    assert out.action["act_disc"].shape == (2, 2)
    assert out.action["act_cont"].shape == (2, 2, CONT_DIM)
    assert torch.isfinite(out.recon["image"]).all()
    assert torch.isfinite(out.prior_logits).all()

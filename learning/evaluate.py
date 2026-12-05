"""Matched-role evaluation and a restricted-action reference check."""

from functools import lru_cache

import numpy as np
import torch

import space_core as core
from reference.run import BASELINES, reference_state
from reference.solve import action_grid, solve_game


class NeuralPolicy:
    def __init__(self, model, deterministic=False):
        self.model = model.eval()
        self.deterministic = deterministic

    @torch.no_grad()
    def action(self, state, config, is_a, rng):
        actor = self.model.actor_a if is_a else self.model.actor_b
        obs = torch.tensor(core.observation(state, config, is_a), dtype=torch.float32)
        raw = actor.mean(obs) if self.deterministic else actor.sample(obs, rng)
        return core.Vec2(*raw.tanh().tolist())


class BaselinePolicy:
    def __init__(self, name):
        self.strategy = BASELINES[name]

    def action(self, state, config, is_a, rng):
        return core.baseline_action(self.strategy, state, config, is_a, rng)


def policy_rng(policy, seed):
    if isinstance(policy, BaselinePolicy):
        return core.Rng(seed)
    return torch.Generator().manual_seed(seed)


def duel(config, state, policy_a, policy_b, seed_a, seed_b):
    rng_a, rng_b = policy_rng(policy_a, seed_a), policy_rng(policy_b, seed_b)
    while True:
        a = policy_a.action(state, config, True, rng_a)
        b = policy_b.action(state, config, False, rng_b)
        result = core.step(state, a, b, config)
        if result.terminated:
            return int(result.reward_a)
        state = result.next_state


def evaluate(config, first, second, seeds):
    seeds = list(seeds)
    if not seeds:
        raise ValueError("evaluation needs at least one seed")
    pairs = []
    for seed in seeds:
        state = core.reset(config, seed)
        rng_a, rng_b = 2 * seed, 2 * seed + 1
        pairs.append([duel(config, state, first, second, rng_a, rng_b),
                      -duel(config, state, second, first, rng_b, rng_a)])
    scores = np.asarray(pairs)
    means = scores.mean(axis=1)
    mean = float(means.mean())
    # Each paired initial condition contributes one bounded observation in [-1, 1].
    radius = float(np.sqrt(2 * np.log(40) / len(means)))
    return {"seeds": len(seeds), "wins": int((scores == 1).sum()),
            "losses": int((scores == -1).sum()), "draws": int((scores == 0).sum()),
            "mean": mean, "ci95": [max(-1, mean - radius), min(1, mean + radius)]}


@torch.no_grad()
def reference_gap(config, policy):
    """Exact responses within the 1D tree after binning the learned x actions."""
    state = reference_state(config, 1)
    actions = action_grid(1)
    moves = [core.Vec2(*a) for a in actions]
    reference, _, _ = solve_game(state, config, actions)
    cuts = torch.atanh(torch.tensor([-0.5, 0.5]))

    def probs(s, is_a):
        actor = policy.model.actor_a if is_a else policy.model.actor_b
        obs = torch.tensor(core.observation(s, config, is_a), dtype=torch.float32)
        if policy.deterministic:
            bin_index = int(torch.bucketize(actor.mean(obs)[0], cuts))
            return np.eye(3)[bin_index]
        gaussian = actor.distribution(obs)
        x = torch.distributions.Normal(gaussian.loc[0], gaussian.scale[0])
        lo, hi = x.cdf(cuts).numpy()
        return np.array([lo, hi - lo, 1 - hi])

    # Python bindings expose mutable states, so cache by the underlying scalars.
    def key(s):
        a, b = s.player_a, s.player_b
        return a.position.x, a.velocity.x, a.hold_frames, b.position.x, b.velocity.x, b.hold_frames, s.remaining_steps

    states = {key(state): state}

    @lru_cache(maxsize=None)
    def descend(k):
        s = states[k]
        matrix = np.empty((3, 3, 3))
        for i, a in enumerate(moves):
            for j, b in enumerate(moves):
                result = core.step(s, a, b, config)
                if result.terminated:
                    matrix[i, j] = result.reward_a
                else:
                    child = key(result.next_state)
                    states.setdefault(child, result.next_state)
                    matrix[i, j] = descend(child)
        a, b = probs(s, True), probs(s, False)
        return (float(a @ matrix[:, :, 0] @ b), float((a @ matrix[:, :, 1]).min()),
                float((matrix[:, :, 2] @ b).max()))

    value, lower, upper = descend(key(state))
    return {"equilibrium": reference.value, "policy_value": value, "lower": lower, "upper": upper,
            "exploitability": upper - lower}

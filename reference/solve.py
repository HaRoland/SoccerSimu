"""Finite-action Bellman–Isaacs reference and a reduced planar HJI example."""

from dataclasses import dataclass
from itertools import product

import numpy as np
from scipy.optimize import linprog

import space_core as core


@dataclass(frozen=True)
class Equilibrium:
    value: float
    a: np.ndarray
    b: np.ndarray
    gap: float


def matrix_game(payoff):
    """Solve a finite simultaneous zero-sum game and certify its saddle gap."""
    m, n = payoff.shape
    i = payoff.min(axis=1).argmax()
    j = payoff.max(axis=0).argmin()
    if payoff[i, :].min() == payoff[:, j].max():
        return Equilibrium(float(payoff[i, j]), np.eye(m)[i], np.eye(n)[j], 0.0)

    def maximizing_mix(matrix):
        rows, cols = matrix.shape
        result = linprog(
            np.r_[np.zeros(rows), -1],
            A_ub=np.column_stack((-matrix.T, np.ones(cols))),
            b_ub=np.zeros(cols),
            A_eq=[np.r_[np.ones(rows), 0]],
            b_eq=[1],
            bounds=[(0, None)] * rows + [(None, None)],
            method="highs",
        )
        if not result.success:
            raise RuntimeError(result.message)
        mix = np.maximum(result.x[:-1], 0)
        return mix / mix.sum()

    a = maximizing_mix(payoff)
    b = maximizing_mix(-payoff.T)
    lower = float(np.min(a @ payoff))
    upper = float(np.max(payoff @ b))
    gap = max(0.0, upper - lower)
    if gap > 1e-7:
        raise RuntimeError(f"matrix saddle gap exceeds tolerance: {gap}")
    return Equilibrium((lower + upper) / 2, a, b, gap)


def action_grid(dimensions):
    if dimensions == 1:
        return [(-1.0, 0.0), (0.0, 0.0), (1.0, 0.0)]
    if dimensions == 2:
        return list(product((-1.0, 0.0, 1.0), repeat=2))
    raise ValueError("dimensions must be 1 or 2")


def solve_game(state, config, actions, *, max_transitions=1_000_000):
    """Backward induction on the reachable tree, with exact-state memoization.

    The horizon is part of the initial state. Changing it changes the game.
    Target and configuration are invariant within the tree.
    """
    if not actions or max_transitions < 1:
        raise ValueError("provide actions and a positive transition budget")
    if state.terminal != core.TerminalReason.NONE or state.remaining_steps == 0:
        raise ValueError("the initial state must be nonterminal")
    moves = [core.Vec2(x, y) for x, y in actions]
    cache = {}
    transitions = 0

    def key(s):
        def player(p):
            return p.position.x, p.position.y, p.velocity.x, p.velocity.y, p.hold_frames

        return player(s.player_a), player(s.player_b), s.remaining_steps

    def recurse(s):
        nonlocal transitions
        k = key(s)
        if k in cache:
            return cache[k]
        payoff = np.empty((len(moves), len(moves)))
        for i, a in enumerate(moves):
            for j, b in enumerate(moves):
                transitions += 1
                if transitions > max_transitions:
                    raise RuntimeError("reference budget exceeded; shorten the horizon or action grid")
                r = core.step(s, a, b, config)
                payoff[i, j] = r.reward_a if r.terminated else recurse(r.next_state).value
        eq = matrix_game(payoff)
        cache[k] = eq
        return eq

    return recurse(state), len(cache), transitions


def radial_hji(d_max, intervals, horizon, steps, speed_a, speed_b):
    """Semi-Lagrangian HJI scheme on planar distance-to-disk coordinates.

    Dynamics are first-order. Each player can move radially toward the disk,
    wait, or move radially away to the capped distance. The payoff is d_b-d_a
    at the horizon, with no simultaneous-contact or hold logic.
    """
    if d_max <= 0 or intervals < 1 or horizon < 0 or steps < 1 or min(speed_a, speed_b) <= 0:
        raise ValueError("invalid HJI parameters")
    d = np.linspace(0, d_max, intervals + 1)
    value = d[None, :] - d[:, None]
    dt = horizon / steps
    next_a = np.clip(d - speed_a * dt, 0, d_max)
    next_b = np.clip(d - speed_b * dt, 0, d_max)
    # Monotonicity makes the inward actions maximin at every step. Interpolate
    # the previous value on each axis at their characteristic feet.
    for _ in range(steps):
        after_a = np.column_stack([np.interp(next_a, d, column) for column in value.T])
        value = np.vstack([np.interp(next_b, d, row) for row in after_a])
    exact = np.maximum(d[None, :] - speed_b * horizon, 0) - np.maximum(
        d[:, None] - speed_a * horizon, 0
    )
    return d, value, exact

"""Conditional space-control fields with independent simulation checks."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

import space_core as core
from learning.evaluate import NeuralPolicy, duel
from learning.ppo import SelfPlay


def load_pool(path, config_path):
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if payload["schema"] != 1 or payload["config"] != config_path.read_text():
        raise ValueError("policy pool version or configuration does not match")
    def policies(name):
        result = []
        for weights in payload[name]:
            model = SelfPlay()
            model.load_state_dict(weights)
            result.append(NeuralPolicy(model))
        return result
    report = payload["report"]
    return policies("rows"), policies("columns"), report["mix_a"], report["mix_b"]


def target_grid(config, cols, rows):
    inset = config.target_radius + config.contest_margin
    x = np.linspace(inset, config.pitch_length - inset, cols)
    y = np.linspace(inset, config.pitch_width - inset, rows)
    return np.array([(xv, yv) for yv in y for xv in x])


def field_samples(config, state, targets, pool, trials, seed):
    rows, columns, mix_a, mix_b = pool
    rng = np.random.default_rng(seed)
    pairings = [(rng.choice(len(rows), p=mix_a), rng.choice(len(columns), p=mix_b),
                 *map(int, rng.integers(0, 2**32, size=2))) for _ in range(trials)]
    probabilities = np.zeros((len(targets), 3))
    center = core.Vec2(state.target.center.x, state.target.center.y)
    try:
        for k, (x, y) in enumerate(targets):
            state.target.center = core.Vec2(x, y)
            for i, j, seed_a, seed_b in pairings:
                result = duel(config, state, rows[i], columns[j], seed_a, seed_b)
                probabilities[k, 1 - result] += 1
    finally:
        state.target.center = center
    return probabilities / trials


def fit_field(points, outcomes, train_mask, seed):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        model = nn.Sequential(nn.Linear(2, 48), nn.Tanh(), nn.Linear(48, 48),
                              nn.Tanh(), nn.Linear(48, 3))
    normalized = (points - points.min(axis=0)) / np.ptp(points, axis=0) * 2 - 1
    x = torch.tensor(normalized, dtype=torch.float32)
    y = torch.tensor(outcomes, dtype=torch.float32)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.007)
    for _ in range(350):
        log_probability = model(x[train_mask]).log_softmax(dim=-1)
        loss = -(y * log_probability).sum(dim=-1).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    with torch.no_grad():
        return model(x).softmax(dim=-1).numpy()


def scenario(config, seed, remaining, velocity_a, velocity_b):
    state = core.reset(config, seed)
    if remaining is not None:
        if not 1 <= remaining <= config.max_steps:
            raise ValueError("remaining steps must fit in the configured horizon")
        state.remaining_steps = remaining
    if velocity_a is not None:
        state.player_a.velocity = core.Vec2(*velocity_a)
    if velocity_b is not None:
        state.player_b.velocity = core.Vec2(*velocity_b)
    return state


def render(points, values, sampled, state, cols, rows, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
    for ax, data, title in zip(axes, [values, sampled], ["Fitted value", "Independent simulation"]):
        plot = ax.pcolormesh(points[:, 0].reshape(rows, cols), points[:, 1].reshape(rows, cols),
                             data.reshape(rows, cols), shading="auto", cmap="RdBu", vmin=-1, vmax=1)
        for label, player, color in [("A", state.player_a, "#225ea8"), ("B", state.player_b, "#b2182b")]:
            p, v = player.position, player.velocity
            ax.scatter(p.x, p.y, c=color, edgecolors="white", s=100, zorder=3)
            ax.annotate(label, (p.x, p.y), xytext=(5, 6), textcoords="offset points")
            ax.quiver(p.x, p.y, v.x, v.y, color=color, angles="xy", scale_units="xy", scale=2, zorder=3)
        ax.set(title=title, xlabel="x (m)", ylabel="y (m)", aspect="equal")
    fig.colorbar(plot, ax=axes, label="P(A win) − P(B win)")
    fig.savefig(path, dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("pool", type=Path)
    parser.add_argument("csv_path", type=Path)
    parser.add_argument("--png", type=Path)
    parser.add_argument("--config", type=Path, default=Path("config.txt"))
    parser.add_argument("--state-seed", type=int, default=3100)
    parser.add_argument("--cols", type=int, default=10)
    parser.add_argument("--rows", type=int, default=8)
    parser.add_argument("--trials", type=int, default=32)
    parser.add_argument("--seed", type=int, default=211)
    parser.add_argument("--remaining", type=int)
    parser.add_argument("--velocity-a", type=float, nargs=2)
    parser.add_argument("--velocity-b", type=float, nargs=2)
    args = parser.parse_args()
    if min(args.cols, args.rows) < 2 or args.trials < 1 or args.seed < 0:
        parser.error("a grid needs at least 2x2 points, positive trials and a nonnegative seed")
    torch.set_num_threads(1)
    config = core.load_config(str(args.config))
    pool = load_pool(args.pool, args.config)
    state = scenario(config, args.state_seed, args.remaining, args.velocity_a, args.velocity_b)
    points = target_grid(config, args.cols, args.rows)
    checker = np.indices((args.rows, args.cols)).sum(axis=0).ravel() % 2 == 0
    observed = field_samples(config, state, points[checker], pool, args.trials, args.seed)
    predicted = fit_field(points, observed, checker, args.seed)
    independent = field_samples(config, state, points, pool, args.trials, args.seed + 1)
    values = predicted[:, 0] - predicted[:, 2]
    sampled = independent[:, 0] - independent[:, 2]
    radius = np.sqrt(2 * np.log(40) / args.trials)
    low, high = np.clip(sampled - radius, -1, 1), np.clip(sampled + radius, -1, 1)
    clear = (low > 0) | (high < 0)

    args.csv_path.parent.mkdir(parents=True, exist_ok=True)
    with args.csv_path.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["x", "y", "fit_cell", "p_a_win", "p_draw", "p_b_win", "value",
                         "mc_p_a_win", "mc_p_draw", "mc_p_b_win", "mc_value", "mc_lower95", "mc_upper95"])
        writer.writerows(zip(points[:, 0], points[:, 1], checker.astype(int), *predicted.T, values,
                             *independent.T, sampled, low, high))
    if args.png:
        args.png.parent.mkdir(parents=True, exist_ok=True)
        render(points, values, sampled, state, args.cols, args.rows, args.png)
    report = {"cells": len(points), "held_out_cells": int((~checker).sum()),
              "held_out_rmse": float(np.sqrt(np.mean((values[~checker] - sampled[~checker]) ** 2))),
              "pointwise_informative_cells": int(clear.sum()),
              "sign_agreement_on_informative_cells": float(np.mean(np.sign(values[clear]) == np.sign(sampled[clear])))
              if clear.any() else None,
              "remaining_steps": state.remaining_steps, "state_seed": args.state_seed}
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

"""Command-line demonstrations of the engine and its reference problems."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np

import space_core as core
from reference.solve import action_grid, radial_hji, solve_game


BASELINES = {
    "random": core.Baseline.RANDOM,
    "greedy": core.Baseline.GREEDY,
    "arrival": core.Baseline.ARRIVAL_TIME,
}


def reference_state(config, dimensions):
    state = core.reset(config, 7)
    y = config.pitch_width / 2
    x = config.pitch_length / 2
    state.target.center = core.Vec2(x, y)
    state.player_a.position = core.Vec2(x - state.target.radius - 0.03, y)
    state.player_b.position = core.Vec2(
        x + state.target.radius + state.target.contest_margin + 0.50,
        y if dimensions == 1 else y + 0.25,
    )
    state.player_a.velocity = core.Vec2(0.1, 0)
    state.player_b.velocity = core.Vec2(-0.45, 0)
    state.remaining_steps = min(config.max_steps, 4 if dimensions == 1 else 3)
    return state


def run_baselines(config, count, a, b):
    results = Counter()
    for seed in range(count):
        state = core.reset(config, seed)
        rng_a, rng_b = core.Rng(2 * seed), core.Rng(2 * seed + 1)
        while True:
            action_a = core.baseline_action(BASELINES[a], state, config, True, rng_a)
            action_b = core.baseline_action(BASELINES[b], state, config, False, rng_b)
            result = core.step(state, action_a, action_b, config)
            if result.terminated:
                results[result.reason.name] += 1
                break
            state = result.next_state
    return {key: results[key] for key in ("A_WIN", "B_WIN", "DRAW")}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("baseline", "dp1d", "dp2d", "hji"))
    parser.add_argument("--config", type=Path, default=Path(__file__).resolve().parents[1] / "config.txt")
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--a", choices=BASELINES, default="greedy")
    parser.add_argument("--b", choices=BASELINES, default="arrival")
    parser.add_argument("--csv", type=Path, help="save the HJI grid and analytic values")
    args = parser.parse_args()

    if args.mode == "hji":
        d, value, exact = radial_hji(4, 320, 1, 240, 1.1, 0.8)
        print(f"maximum HJI error: {np.max(np.abs(value - exact)):.6f} m")
        if args.csv:
            a, b = np.meshgrid(d, d, indexing="ij")
            np.savetxt(args.csv, np.column_stack((a.ravel(), b.ravel(), value.ravel(), exact.ravel())),
                       delimiter=",", header="d_a,d_b,numerical,analytic", comments="")
        return

    config = core.load_config(str(args.config))
    if args.mode == "baseline":
        if args.episodes <= 0:
            parser.error("episodes must be positive")
        print(run_baselines(config, args.episodes, args.a, args.b))
        return

    dimensions = 1 if args.mode == "dp1d" else 2
    actions = action_grid(dimensions)
    state = reference_state(config, dimensions)
    eq, states, transitions = solve_game(state, config, actions)
    print(f"value={eq.value:.8f}, root saddle gap={eq.gap:.2g}, "
          f"states={states}, transitions={transitions}")
    for label, mix in (("A", eq.a), ("B", eq.b)):
        print(label, [(action, float(p)) for action, p in zip(actions, mix) if p > 0])


if __name__ == "__main__":
    main()

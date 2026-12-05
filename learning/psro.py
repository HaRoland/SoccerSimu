"""PSRO with frozen role-specific snapshots and holdout response evaluation."""

import argparse
from copy import deepcopy
import json
from pathlib import Path

import numpy as np
import torch

import space_core as core
from learning.evaluate import NeuralPolicy, duel
from learning.ppo import SelfPlay, Settings, Trainer, load_checkpoint
from reference.solve import matrix_game


def snapshot(model):
    return NeuralPolicy(deepcopy(model).requires_grad_(False))


def payoff(config, rows, columns, seeds):
    """Use common initial states and random streams for the entire cross-play table."""
    sampled = np.empty((len(seeds), len(rows), len(columns)))
    for k, seed in enumerate(seeds):
        state = core.reset(config, seed)
        for i, row in enumerate(rows):
            for j, column in enumerate(columns):
                sampled[k, i, j] = duel(config, state, row, column, 2 * seed, 2 * seed + 1)
    return sampled


def response(config_path, candidates, weights, role, seed, iterations, episodes):
    trainer = Trainer(config_path, Settings(seed=seed, episodes=episodes))
    # Starting from a likely incumbent reduces the cost of the local search.
    incumbent = candidates[int(np.argmax(weights))].model
    trainer.model.load_state_dict(incumbent.state_dict())
    opponent_role = "actor_b" if role == "A" else "actor_a"

    def opponent(rng):
        index = rng.choice(len(candidates), p=weights)
        return getattr(candidates[index].model, opponent_role)

    for _ in range(iterations):
        trainer.update(role=role, opponent_factory=opponent)
    return snapshot(trainer.model)


def statistics(values, low, high):
    mean = float(values.mean())
    radius = float((high - low) * np.sqrt(np.log(40) / (2 * len(values))))
    return {"mean": mean, "ci95": [max(low, mean - radius), min(high, mean + radius)]}


def run(config_path, initial, rounds, iterations, episodes, games, seed):
    config = core.load_config(str(config_path))
    rows, columns = [initial], [initial]
    validation = range(5000, 5000 + games)
    test = range(7000, 7000 + games)
    for round_index in range(rounds):
        matrix = payoff(config, rows, columns, validation).mean(axis=0)
        eq = matrix_game(matrix)
        rows.append(response(config_path, columns, eq.b, "A", seed + 2 * round_index, iterations, episodes))
        columns.append(response(config_path, rows[:-1], eq.a, "B", seed + 2 * round_index + 1, iterations, episodes))

    matrix = payoff(config, rows, columns, validation).mean(axis=0)
    eq = matrix_game(matrix)
    oracle_a = response(config_path, columns, eq.b, "A", seed + 2 * rounds, iterations, episodes)
    oracle_b = response(config_path, rows, eq.a, "B", seed + 2 * rounds + 1, iterations, episodes)
    results = payoff(config, [*rows, oracle_a], [*columns, oracle_b], test)
    equilibrium_samples = eq.a @ results[:, :-1, :-1] @ eq.b
    advantage_a = results[:, -1, :-1] @ eq.b - equilibrium_samples
    advantage_b = equilibrium_samples - results[:, :-1, -1] @ eq.a
    report = {"validation_matrix": matrix.tolist(), "mix_a": eq.a.tolist(), "mix_b": eq.b.tolist(),
              "restricted_value": eq.value, "matrix_saddle_gap": eq.gap,
              "test_value": statistics(equilibrium_samples, -1, 1),
              "test_oracle_gain_a": statistics(advantage_a, -2, 2),
              "test_oracle_gain_b": statistics(advantage_b, -2, 2),
              "validation_seeds": [validation.start, validation.stop],
              "test_seeds": [test.start, test.stop]}
    return rows, columns, report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("initial", type=Path)
    parser.add_argument("pool", type=Path)
    parser.add_argument("--config", type=Path, default=Path("config.txt"))
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--oracle-iterations", type=int, default=10)
    parser.add_argument("--episodes", type=int, default=16)
    parser.add_argument("--games", type=int, default=50)
    parser.add_argument("--seed", type=int, default=101)
    args = parser.parse_args()
    if (not 1 <= args.games <= 1000 or min(args.rounds, args.oracle_iterations, args.episodes) < 1
            or args.seed < 0):
        parser.error("rounds, iterations, episodes and seed must be valid; games must be in 1..1000")
    if args.pool.exists():
        parser.error("pool already exists")
    torch.set_num_threads(1)
    checkpoint = load_checkpoint(args.initial, args.config)
    model = SelfPlay()
    model.load_state_dict(checkpoint["model"])
    rows, columns, report = run(args.config, snapshot(model), args.rounds, args.oracle_iterations,
                                args.episodes, args.games, args.seed)
    args.pool.parent.mkdir(parents=True, exist_ok=True)
    with args.pool.open("xb") as stream:
        torch.save({"schema": 1, "config": args.config.read_text(),
                    "rows": [p.model.state_dict() for p in rows],
                    "columns": [p.model.state_dict() for p in columns],
                    "report": report, "seed": args.seed}, stream)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

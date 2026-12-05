"""Train, resume, and evaluate a 1v1 checkpoint."""

import argparse
import json
from pathlib import Path

import torch

import space_core as core
from learning.evaluate import BaselinePolicy, NeuralPolicy, evaluate, reference_gap
from learning.ppo import SelfPlay, Settings, Trainer, load_checkpoint
from reference.run import BASELINES


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("config.txt"))
    sub = parser.add_subparsers(dest="command", required=True)
    training = sub.add_parser("train")
    training.add_argument("checkpoint", type=Path)
    training.add_argument("--iterations", type=int, default=20)
    training.add_argument("--episodes", type=int)
    training.add_argument("--seed", type=int)
    training.add_argument("--resume", action="store_true")
    scoring = sub.add_parser("evaluate")
    scoring.add_argument("checkpoint", type=Path)
    scoring.add_argument("--games", type=int, default=100, help="initial states, each played in both roles")
    scoring.add_argument("--split", choices=["validation", "test"], default="validation")
    scoring.add_argument("--deterministic", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)

    if args.command == "train":
        if args.iterations < 1:
            parser.error("--iterations must be positive")
        if args.resume:
            if args.episodes is not None or args.seed is not None:
                parser.error("a resumed run inherits --seed and --episodes")
            trainer = Trainer.restore(args.checkpoint, args.config)
        else:
            if args.checkpoint.exists():
                parser.error("checkpoint exists; use --resume or a new checkpoint path")
            options = {key: value for key, value in {"seed": args.seed, "episodes": args.episodes}.items()
                       if value is not None}
            trainer = Trainer(args.config, Settings(**options))
        for _ in range(args.iterations):
            metrics = trainer.update()
            trainer.save(args.checkpoint)
            print(json.dumps(metrics), flush=True)
        return

    if not 1 <= args.games <= 1000:
        parser.error("--games must be between 1 and 1000")
    checkpoint = load_checkpoint(args.checkpoint, args.config)
    model = SelfPlay()
    model.load_state_dict(checkpoint["model"])
    policy = NeuralPolicy(model, args.deterministic)
    config = core.load_config(str(args.config))
    start = 1000 if args.split == "validation" else 3000
    report = {"iteration": checkpoint["iteration"], "split": args.split,
              "config": checkpoint["config"], "seed_start": start,
              "deterministic": args.deterministic,
              "baselines": {name: evaluate(config, policy, BaselinePolicy(name), range(start, start + args.games))
                            for name in BASELINES},
              "reference_1d": reference_gap(config, policy)}
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

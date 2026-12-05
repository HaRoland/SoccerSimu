"""Tactical episode replays and paired candidate comparisons."""

import argparse
from collections import Counter
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np

import space_core as core
from team.football import Ball, FootballState, Rules, step, tactical_policy
from team.occupation import start


def kickoff(config, players, seed, side):
    formation = start(config, players, seed)
    team = formation.a if side == "A" else formation.b
    carrier = max(range(players), key=lambda i: team[i].position[0] * (1 if side == "A" else -1))
    ball = Ball(team[carrier].position, owner=(side, carrier), last_touch=side)
    return FootballState(formation.a, formation.b, ball, config.max_steps)


def play(config, rules, initial, policy_a, policy_b, *, first_kick=None):
    state = initial
    frames = []
    while state.result is None:
        a, kick_a = (policy_a(config, state, "A") if callable(policy_a)
                     else tactical_policy(config, state, "A", policy_a))
        b, kick_b = (policy_b(config, state, "B") if callable(policy_b)
                     else tactical_policy(config, state, "B", policy_b))
        kick = first_kick if first_kick is not None and not frames else kick_a or kick_b
        frame = step(config, rules, state, a, b, kick)
        frames.append({"actions": {"A": a, "B": b}, "kick": None if kick is None else asdict(kick),
                       "events": frame.events, "state": asdict(frame.state)})
        state = frame.state
    return {"initial": asdict(initial), "result": state.result, "frames": frames}


def outcome(replay, side):
    opponent = "B" if side == "A" else "A"
    result = replay["result"]
    return 1 if result == f"goal_{side}" else -1 if result == f"goal_{opponent}" else 0


def metrics(replay, side):
    changes = sum(event == f"turnover_{side}" or event == f"interception_{side}"
                  for frame in replay["frames"] for event in frame["events"])
    own = sum(frame["state"]["ball"]["owner"] is not None and frame["state"]["ball"]["owner"][0] == side
              for frame in replay["frames"])
    scored = int(replay["result"] == f"goal_{side}")
    conceded = int(replay["result"] == f"goal_{'B' if side == 'A' else 'A'}")
    return [outcome(replay, side), scored, conceded, changes, own / len(replay["frames"])]


def compare(config, rules, groups):
    """Paired comparisons with a cluster of scenarios per independent seed."""
    grouped = []
    total = 0
    distribution = Counter()
    for initials in groups:
        pairs = []
        for side, initial in initials:
            direct = play(config, rules, initial, "direct", "direct")
            support = play(config, rules, initial, "support" if side == "A" else "direct",
                           "support" if side == "B" else "direct")
            pairs.append([metrics(direct, side), metrics(support, side)])
            terminal = support["result"]
            status = terminal if terminal in ("timeout", "out") else "scored" if outcome(support, side) == 1 else "conceded"
            distribution[status] += 1
        if not pairs:
            raise ValueError("a seed group must contain at least one scenario")
        grouped.append(np.mean(pairs, axis=0))
        total += len(pairs)
    if not grouped:
        raise ValueError("at least one seed group is required")
    matrix = np.asarray(grouped)
    names = ("net_goals", "goals_for", "goals_against", "recoveries", "possessed_frame_share")
    output = {"scenarios": total, "seed_groups": len(grouped),
              "support_outcomes": dict(sorted(distribution.items()))}
    for i, name in enumerate(names):
        means = matrix[:, :, i].mean(axis=0)
        output[name] = {"direct": float(means[0]), "support": float(means[1]),
                        "difference": float(means[1] - means[0])}
    n = len(grouped)
    d = output["net_goals"]["difference"]
    radius = float(4 * np.sqrt(np.log(40) / (2 * n)))
    output["net_goals"]["difference_ci95"] = [max(-2, d - radius), min(2, d + radius)]
    return output


def save_json(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(content, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("config.txt"))
    parser.add_argument("--players", choices=(2, 3, 4, 5), type=int, default=5)
    parser.add_argument("--seed", type=int, default=100)
    parser.add_argument("--games", type=int, default=50)
    parser.add_argument("--replay", type=Path)
    args = parser.parse_args()
    if args.games < 1 or args.seed < 0:
        parser.error("provide a positive scenario count and a nonnegative seed")
    config = core.load_config(str(args.config))
    rules = Rules(goal_width=min(4, config.pitch_width / 2))
    if args.replay:
        initial = kickoff(config, args.players, args.seed, "A")
        save_json(args.replay, play(config, rules, initial, "support", "direct"))
    groups = [[(side, kickoff(config, args.players, seed, side)) for side in ("A", "B")]
              for seed in range(args.seed, args.seed + args.games)]
    print(json.dumps(compare(config, rules, groups), indent=2))


if __name__ == "__main__":
    main()

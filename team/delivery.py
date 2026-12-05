"""11v11 scenario, replay verification, and tactical evaluation commands."""

import argparse
import csv
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np

import space_core as core
from team.football import Kick, Rules, step
from team.match import compare, outcome, play, save_json
from team.scenarios import DEFAULT_CONFIG, SCENARIOS, decode_scenario, decode_state, encode_scenario, form


def rules_for(config):
    return Rules(goal_width=min(7.32, config.pitch_width / 2), pass_speed=18, shot_speed=26, drag=0.65)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def verify_replay(config, payload, config_hash):
    if payload["schema"] != 1 or payload["config_sha256"] != config_hash:
        raise ValueError("replay format or configuration does not match")
    rules = Rules(**payload["rules"])
    replay = payload["replay"]
    state = decode_state(replay["initial"])
    if len(state.a) != 11 or len(state.b) != 11:
        raise ValueError("replay must contain eleven players per side")
    for k, record in enumerate(replay["frames"], 1):
        raw = record["kick"]
        kick = None if raw is None else Kick(raw["kind"], tuple(raw["target"]))
        frame = step(config, rules, state, record["actions"]["A"], record["actions"]["B"], kick)
        if frame.state != decode_state(record["state"]) or frame.events != tuple(record["events"]):
            raise ValueError(f"recorded transition differs at frame {k}")
        state = frame.state
    if state.result is None or state.result != replay["result"]:
        raise ValueError("replay lacks its declared terminal result")
    return len(replay["frames"])


def evaluate(config, rules, seed, groups, patterns):
    report = {}
    for pattern in patterns:
        states = [[(side, form(config, pattern, i, side)) for side in ("A", "B")]
                  for i in range(seed, seed + groups)]
        started = perf_counter()
        totals = compare(config, rules, states)
        totals["wall_seconds"] = perf_counter() - started
        report[pattern] = totals
    return report


def field(config, rules, states, focal, cols, rows):
    """Conditional pass-direction scan on paired initial states."""
    if any(state.ball.owner is None or state.ball.owner[0] != focal for state in states):
        raise ValueError("tactical pass scan requires the focal side to start in possession")
    policy_a = "support" if focal == "A" else "direct"
    policy_b = "support" if focal == "B" else "direct"
    baselines = np.array([outcome(play(config, rules, s, policy_a, policy_b), focal) for s in states])
    grid_x = np.linspace(config.pitch_length * 0.10, config.pitch_length * 0.90, cols)
    grid_y = np.linspace(config.pitch_width * 0.10, config.pitch_width * 0.90, rows)
    radius = float(4 * np.sqrt(np.log(40) / (2 * len(states))))
    for y in grid_y:
        for x in grid_x:
            target = float(x), float(y)
            if any(state.ball.position == target for state in states):
                continue
            values = np.array([outcome(play(config, rules, s, policy_a, policy_b,
                                           first_kick=Kick("pass", target)), focal) for s in states])
            difference = float((values - baselines).mean())
            yield (x, y, len(states), float((values == 1).mean()), float((values == -1).mean()),
                   float(values.mean()), float(baselines.mean()), difference,
                   max(-2, difference - radius), min(2, difference + radius))


def html_replay(path, payload, config):
    template = Path(__file__).with_name("replay.html").read_text()
    data = {**payload, "pitch": {"length": config.pitch_length, "width": config.pitch_width,
                                 "time_step": config.time_step}}
    encoded = json.dumps(data, ensure_ascii=False, allow_nan=False).replace("<", "\\u003c")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(template.replace("REPLAY_PAYLOAD", encoded, 1))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    sub = parser.add_subparsers(dest="command", required=True)
    scenario = sub.add_parser("scenario")
    scenario.add_argument("pattern", choices=SCENARIOS)
    scenario.add_argument("output", type=Path)
    scenario.add_argument("--seed", type=int, default=21)
    scenario.add_argument("--focal", choices=("A", "B"), default="A")
    replay = sub.add_parser("replay")
    replay.add_argument("scenario", type=Path)
    replay.add_argument("output", type=Path)
    replay.add_argument("--html", type=Path)
    replay.add_argument("--policy-a", choices=("direct", "support"), default="support")
    replay.add_argument("--policy-b", choices=("direct", "support"), default="direct")
    verify = sub.add_parser("verify")
    verify.add_argument("replay", type=Path)
    scoring = sub.add_parser("evaluate")
    scoring.add_argument("output", type=Path)
    scoring.add_argument("--seed", type=int, default=100)
    scoring.add_argument("--groups", type=int, default=20)
    scoring.add_argument("--pattern", choices=SCENARIOS)
    grid = sub.add_parser("field")
    grid.add_argument("output", type=Path)
    grid.add_argument("--seed", type=int, default=200)
    grid.add_argument("--groups", type=int, default=8)
    grid.add_argument("--pattern", choices=("progression", "shooting"), default="progression")
    grid.add_argument("--cols", type=int, default=7)
    grid.add_argument("--rows", type=int, default=5)
    args = parser.parse_args()
    config = core.load_config(str(args.config))
    rules = rules_for(config)
    config_hash = digest(args.config)

    if args.command == "scenario":
        scenario_data = encode_scenario(form(config, args.pattern, args.seed, args.focal), args.focal)
        save_json(args.output, {"pattern": args.pattern, "seed": args.seed, **scenario_data})
    elif args.command == "replay":
        original = json.loads(args.scenario.read_text())
        state, focal = decode_scenario(original, config)
        result = play(config, rules, state, args.policy_a, args.policy_b)
        payload = {"schema": 1, "config_sha256": config_hash, "rules": asdict(rules), "focal": focal,
                   "pattern": original.get("pattern", "custom"), "policy_a": args.policy_a,
                   "policy_b": args.policy_b, "replay": result}
        verify_replay(config, payload, config_hash)
        save_json(args.output, payload)
        if args.html:
            html_replay(args.html, payload, config)
    elif args.command == "verify":
        payload = json.loads(args.replay.read_text())
        print(json.dumps({"verified_frames": verify_replay(config, payload, config_hash)}))
    elif args.command == "evaluate":
        if args.groups < 1:
            parser.error("--groups must be positive")
        patterns = [args.pattern] if args.pattern else SCENARIOS
        report = evaluate(config, rules, args.seed, args.groups, patterns)
        save_json(args.output, {"config_sha256": config_hash, "seed": args.seed, "results": report})
    else:
        if min(args.groups, args.cols, args.rows) < 1:
            parser.error("field sample count and grid size must be positive")
        states = [form(config, args.pattern, seed) for seed in range(args.seed, args.seed + args.groups)]
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["x", "y", "scenarios", "p_score", "p_concede", "net_goals", "baseline",
                             "delta", "delta_lower95", "delta_upper95"])
            writer.writerows(field(config, rules, states, "A", args.cols, args.rows))


if __name__ == "__main__":
    main()

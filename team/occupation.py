"""Team space control over the shared motion engine."""

import argparse
from dataclasses import dataclass, replace
import json
from math import dist, hypot
from pathlib import Path

import numpy as np

import space_core as core


ZERO = (0.0, 0.0)


@dataclass(frozen=True)
class Body:
    position: tuple[float, float]
    velocity: tuple[float, float] = ZERO


@dataclass(frozen=True)
class TeamState:
    a: tuple[Body, ...]
    b: tuple[Body, ...]
    target: tuple[float, float]
    remaining: int
    hold_a: int = 0
    hold_b: int = 0
    result: str | None = None


def advance(config, a, b, actions_a, actions_b):
    if len(a) != len(actions_a) or len(b) != len(actions_b):
        raise ValueError("assign one action to each player")
    bodies = [core.PlayerState(core.Vec2(*p.position), core.Vec2(*p.velocity)) for p in (*a, *b)]
    actions = [core.Vec2(*x) for x in (*actions_a, *actions_b)]
    params = [config.player_a] * len(a) + [config.player_b] * len(b)
    stepped = core.advance_players(bodies, actions, params, config)
    result = tuple(Body((p.position.x, p.position.y), (p.velocity.x, p.velocity.y)) for p in stepped)
    return result[:len(a)], result[len(a):]


def start(config, players, seed):
    if players < 1:
        raise ValueError("a team must have players")
    rng = np.random.default_rng(seed)
    sample = core.reset(config, seed)
    radius = config.player_a.body_radius + config.player_b.body_radius
    radius = max(radius, 2 * config.player_a.body_radius, 2 * config.player_b.body_radius)
    # Symmetric start distribution, with roles playing from opposite sides.
    centers = []
    for i in range(2 * players):
        half = i >= players
        for _ in range(10000):
            p = (float(rng.uniform(0.12, 0.42) + 0.46 * half) * config.pitch_length,
                 float(rng.uniform(0.08, 0.92)) * config.pitch_width)
            if all(dist(p, other.position) >= radius for other in centers):
                centers.append(Body(p))
                break
        else:
            raise ValueError("cannot place teams without overlap in the configured field")
    return TeamState(tuple(centers[:players]), tuple(centers[players:]),
                     (sample.target.center.x, sample.target.center.y), config.max_steps)


def occupies(team, other, target, radius, margin):
    return (any(dist(p.position, target) <= radius for p in team)
            and all(dist(p.position, target) > radius + margin for p in other))


def step(config, state, actions_a, actions_b):
    if state.result or state.remaining <= 0:
        raise ValueError("the episode has ended")
    a, b = advance(config, state.a, state.b, actions_a, actions_b)
    hold_a = state.hold_a + 1 if occupies(a, b, state.target, config.target_radius, config.contest_margin) else 0
    hold_b = state.hold_b + 1 if occupies(b, a, state.target, config.target_radius, config.contest_margin) else 0
    remaining = state.remaining - 1
    result = ("A" if hold_a >= config.hold_frames_required else
              "B" if hold_b >= config.hold_frames_required else
              "draw" if remaining == 0 else None)
    return replace(state, a=a, b=b, remaining=remaining, hold_a=hold_a, hold_b=hold_b, result=result)


def steer(body, target, speed, acceleration, dt):
    x, y = (q - p for p, q in zip(body.position, target))
    d = hypot(x, y)
    requested = min(speed, (2 * acceleration * d) ** 0.5, d / dt)
    vx, vy = (requested * x / d, requested * y / d) if d else ZERO
    ax, ay = (vx - body.velocity[0]) / (acceleration * dt), (vy - body.velocity[1]) / (acceleration * dt)
    scale = max(1.0, hypot(ax, ay))
    return ax / scale, ay / scale


def policy(config, state, is_a, coordinated):
    team, other = (state.a, state.b) if is_a else (state.b, state.a)
    player = config.player_a if is_a else config.player_b
    chaser = min(range(len(team)), key=lambda i: dist(team[i].position, state.target))
    threat = min(other, key=lambda p: dist(p.position, state.target))
    dx, dy = (p - t for p, t in zip(threat.position, state.target))
    distance = hypot(dx, dy)
    nx, ny = (dx / distance, dy / distance) if distance else (1.0, 0.0)
    targets = [state.target] * len(team)
    if coordinated:
        flank = 0
        for i in range(len(team)):
            if i == chaser:
                continue
            lateral = (1 if flank % 2 == 0 else -1) * (1 + flank // 2) * 2 * player.body_radius
            flank += 1
            forward = config.target_radius + config.contest_margin + player.body_radius
            tx = state.target[0] + forward * nx - lateral * ny
            ty = state.target[1] + forward * ny + lateral * nx
            targets[i] = min(config.pitch_length, max(0, tx)), min(config.pitch_width, max(0, ty))
    return tuple(steer(body, target, player.max_speed, player.max_acceleration, config.time_step)
                 for body, target in zip(team, targets))


def paired_trials(config, players, games):
    result = {"wins": 0, "losses": 0, "draws": 0}
    for seed in range(games):
        initial = start(config, players, seed)
        for team_a in (True, False):
            state = initial
            while state.result is None:
                state = step(config, state, policy(config, state, True, team_a),
                             policy(config, state, False, not team_a))
            winner = "A" if team_a else "B"
            result["draws" if state.result == "draw" else "wins" if state.result == winner else "losses"] += 1
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("config.txt"))
    parser.add_argument("--players", type=int, choices=(2, 3), default=2)
    parser.add_argument("--games", type=int, default=40)
    args = parser.parse_args()
    if args.games < 1:
        parser.error("--games must be positive")
    config = core.load_config(str(args.config))
    print(json.dumps(paired_trials(config, args.players, args.games)))


if __name__ == "__main__":
    main()

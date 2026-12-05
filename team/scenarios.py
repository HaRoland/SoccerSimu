"""Standard 11v11 scenario generation and portable scenario data."""

from dataclasses import asdict
from pathlib import Path

import numpy as np

from team.football import Ball, FootballState
from team.occupation import Body, ZERO


SCENARIOS = ("progression", "pressing", "transition", "shooting")
FORMATION = ((0.07, 0.50), (0.20, 0.14), (0.19, 0.37), (0.19, 0.63), (0.20, 0.86),
             (0.33, 0.25), (0.30, 0.50), (0.33, 0.75),
             (0.43, 0.18), (0.42, 0.50), (0.43, 0.82))
DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "football-config.txt"


def form(config, pattern, seed, focal="A"):
    if pattern not in SCENARIOS or focal not in ("A", "B"):
        raise ValueError("unknown scenario or focal side")
    rng = np.random.default_rng(seed)
    a = list(FORMATION)
    b = [(1 - x, y) for x, y in FORMATION]
    location = (0.49, 0.51)
    owner = ("A", 9)
    if pattern == "progression":
        a[9] = (0.46, 0.46)
        a[10] = (0.52, 0.78)
    elif pattern == "pressing":
        b[9] = (0.54, 0.46)
        a[9] = (0.51, 0.47)
        owner = ("B", 9)
    elif pattern == "transition":
        a[9] = (0.47, 0.50)
        b[9] = (0.53, 0.52)
        owner = None
    else:
        a[9] = (0.85, 0.43)
        b[0] = (0.95, 0.53)

    def place(positions):
        result = []
        for x, y in positions:
            dx, dy = rng.uniform(-0.005, 0.005, 2)
            px, py = (float(x + dx) * config.pitch_length, float(y + dy) * config.pitch_width)
            result.append(Body((px, py)))
        return tuple(result)

    a, b = place(a), place(b)
    if owner:
        team = a if owner[0] == "A" else b
        ball = Ball(team[owner[1]].position, owner=owner, last_touch=owner[0])
    else:
        ball = Ball((location[0] * config.pitch_length, location[1] * config.pitch_width), (1.8, 0.4),
                    last_touch="B")
    return FootballState(a, b, ball, config.max_steps) if focal == "A" else mirror(config, a, b, ball)


def mirror(config, a, b, ball):
    def point(p):
        return config.pitch_length - p[0], p[1]

    def velocity(v):
        return -v[0], v[1]

    def team(players):
        return tuple(Body(point(body.position), velocity(body.velocity)) for body in players)

    def other(side):
        if side is None:
            return None
        return "B" if side == "A" else "A"

    owner = None if ball.owner is None else (other(ball.owner[0]), ball.owner[1])
    return FootballState(team(b), team(a), Ball(point(ball.position), velocity(ball.velocity),
                         owner=owner, last_touch=other(ball.last_touch)), config.max_steps)


def decode_state(raw):
    def bodies(team):
        return tuple(Body(tuple(p["position"]), tuple(p.get("velocity", ZERO))) for p in team)

    values = dict(raw["ball"])
    values["position"] = tuple(values["position"])
    values["velocity"] = tuple(values.get("velocity", ZERO))
    for key in ("owner", "released_by", "protected_from"):
        if values.get(key) is not None:
            values[key] = tuple(values[key])
    return FootballState(bodies(raw["a"]), bodies(raw["b"]), Ball(**values), raw["remaining"], raw.get("result"))


def decode_scenario(payload, config):
    if payload.get("schema") != 1 or payload.get("focal") not in ("A", "B"):
        raise ValueError("expected schema 1 and focal side A or B")
    state = decode_state(payload["initial"])
    if len(state.a) != 11 or len(state.b) != 11 or state.result is not None:
        raise ValueError("scenario must start with eleven active players per side")
    if not isinstance(state.remaining, int) or not 1 <= state.remaining <= config.max_steps:
        raise ValueError("scenario horizon is outside configured limits")
    return state, payload["focal"]


def encode_scenario(state, focal):
    return {"schema": 1, "focal": focal, "initial": asdict(state)}

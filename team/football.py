"""Finite-horizon small-sided football over the shared motion engine."""

from dataclasses import dataclass, replace
import math

from team.occupation import Body, ZERO, advance, steer


Point = tuple[float, float]
Owner = tuple[str, int]


@dataclass(frozen=True)
class Rules:
    goal_width: float = 4.0
    control_radius: float = 0.6
    tackle_radius: float = 0.85
    pass_speed: float = 12.0
    shot_speed: float = 18.0
    drag: float = 1.0

    def validate(self, config):
        if not all(math.isfinite(v) and v > 0 for v in
                   (self.goal_width, self.control_radius, self.tackle_radius, self.pass_speed, self.shot_speed)):
            raise ValueError("ball and goal parameters must be finite and positive")
        if self.goal_width > config.pitch_width or not math.isfinite(self.drag) or self.drag < 0:
            raise ValueError("invalid goal width or ball drag")


@dataclass(frozen=True)
class Ball:
    position: Point
    velocity: Point = ZERO
    owner: Owner | None = None
    released_by: Owner | None = None
    last_touch: str | None = None
    protected_from: Owner | None = None


@dataclass(frozen=True)
class Kick:
    kind: str
    target: Point


@dataclass(frozen=True)
class FootballState:
    a: tuple[Body, ...]
    b: tuple[Body, ...]
    ball: Ball
    remaining: int
    result: str | None = None


@dataclass(frozen=True)
class Frame:
    state: FootballState
    events: tuple[str, ...]


def delta(a, b):
    return a[0] - b[0], a[1] - b[1]


def at(a, b, fraction):
    return tuple(p + (q - p) * fraction for p, q in zip(a, b))


def touch_time(p0, p1, q0, q1, radius):
    p = delta(p0, q0)
    v = delta(delta(p1, p0), delta(q1, q0))
    c = p[0] ** 2 + p[1] ** 2 - radius ** 2
    if c <= 0:
        return 0.0
    a = v[0] ** 2 + v[1] ** 2
    b = 2 * (p[0] * v[0] + p[1] * v[1])
    discriminant = b * b - 4 * a * c
    if a <= 0 or b >= 0 or discriminant < 0:
        return math.inf
    time = 2 * c / (-b + math.sqrt(discriminant))
    return time if time <= 1 else math.inf


def boundary(config, rules, p0, p1):
    limits = (config.pitch_length, config.pitch_width)
    candidates = []
    for axis, end in enumerate(limits):
        start = p0[axis]
        final = p1[axis]
        if final < 0 or (axis == 0 and final == 0 and start > 0):
            candidates.append((start / (start - final), axis, False))
        elif final > end or (axis == 0 and final == end and start < end):
            candidates.append(((end - start) / (final - start), axis, True))
    if not candidates:
        return math.inf, None
    time, axis, high = min(candidates)
    point = at(p0, p1, time)
    if axis == 0 and abs(point[1] - config.pitch_width / 2) <= rules.goal_width / 2:
        return time, "goal_A" if high else "goal_B"
    return time, "out"


def body_paths(state, a, b):
    return {(side, i): (p.position, q.position)
            for side, old, new in (("A", state.a, a), ("B", state.b, b))
            for i, (p, q) in enumerate(zip(old, new))}


def move_ball(config, rules, ball, paths, kick):
    events = []
    if kick is not None:
        if kick.kind not in ("pass", "shot") or ball.owner not in paths:
            raise ValueError("only the possessor can request a pass or shot")
        aim = delta(kick.target, ball.position)
        length = math.hypot(*aim)
        if length <= 0 or not math.isfinite(length):
            raise ValueError("kick target must define a finite direction")
        speed = rules.pass_speed if kick.kind == "pass" else rules.shot_speed
        ball = Ball(ball.position, tuple(x * speed / length for x in aim),
                    released_by=ball.owner, last_touch=ball.owner[0])
        events.append(f"{kick.kind}_{ball.last_touch}")

    if ball.owner is not None:
        old_owner = ball.owner
        p0, p1 = paths[old_owner]
        blocked = ball.protected_from
        if blocked is not None and math.dist(p0, paths[blocked][0]) > rules.tackle_radius:
            blocked = None
        candidates = [(touch_time(p0, p1, *path, rules.tackle_radius), player)
                      for player, path in paths.items() if player[0] != old_owner[0] and player != blocked]
        time, tackler = min(candidates, default=(math.inf, None))
        if time < math.inf:
            events.append(f"turnover_{tackler[0]}")
            return Ball(paths[tackler][1], owner=tackler, last_touch=tackler[0],
                        protected_from=old_owner), None, events
        return replace(ball, position=p1, protected_from=blocked), None, events

    p0 = ball.position
    p1 = tuple(p + v * config.time_step for p, v in zip(p0, ball.velocity))
    release = ball.released_by
    if release is not None and math.dist(p0, paths[release][0]) > rules.control_radius + 1e-10:
        release = None
    line_time, end = boundary(config, rules, p0, p1)
    touches = sorted((touch_time(p0, p1, *path, rules.control_radius), player)
                     for player, path in paths.items() if player != release)
    time, receiver = touches[0]
    if time < line_time:
        tied = [player for hit, player in touches if abs(hit - time) <= 1e-10]
        if any(player[0] != receiver[0] for player in tied):
            events.append("contested_ball")
            return Ball(at(p0, p1, time), last_touch=ball.last_touch), None, events
        if ball.last_touch and ball.last_touch != receiver[0]:
            events.append(f"interception_{receiver[0]}")
        else:
            events.append(f"receive_{receiver[0]}")
        return Ball(paths[receiver][1], owner=receiver, last_touch=receiver[0]), None, events
    if end:
        return Ball(at(p0, p1, line_time), last_touch=ball.last_touch), end, [*events, end]
    decay = math.exp(-rules.drag * config.time_step)
    return Ball(p1, tuple(v * decay for v in ball.velocity), released_by=release,
                last_touch=ball.last_touch), None, events


def step(config, rules, state, actions_a, actions_b, kick=None):
    rules.validate(config)
    if not state.a or not state.b or state.result or state.remaining <= 0:
        raise ValueError("step needs two active teams and an unfinished episode")
    if not all(math.isfinite(x) for x in (*state.ball.position, *state.ball.velocity)):
        raise ValueError("ball position and velocity must be finite")
    x, y = state.ball.position
    if not (0 <= x <= config.pitch_length and 0 <= y <= config.pitch_width):
        raise ValueError("an active ball must start within the pitch")
    a, b = advance(config, state.a, state.b, actions_a, actions_b)
    paths = body_paths(state, a, b)
    for player in (state.ball.owner, state.ball.released_by, state.ball.protected_from):
        if player is not None and player not in paths:
            raise ValueError("unknown player referenced by the ball")
    if state.ball.owner is not None and math.dist(state.ball.position, paths[state.ball.owner][0]) > 1e-10:
        raise ValueError("the ball position must match its possessor")
    ball, result, events = move_ball(config, rules, state.ball, paths, kick)
    if result is None and state.remaining == 1:
        result = "timeout"
        events.append(result)
    return Frame(FootballState(a, b, ball, state.remaining - 1, result), tuple(events))


def tactical_policy(config, state, side, kind):
    if kind not in ("direct", "support"):
        raise ValueError("unknown tactical policy")
    team, other, params = ((state.a, state.b, config.player_a) if side == "A"
                           else (state.b, state.a, config.player_b))
    attack = 1 if side == "A" else -1
    goal = (config.pitch_length if side == "A" else 0, config.pitch_width / 2)
    target_ball = state.ball.position
    carrier = state.ball.owner
    pursuer = min(range(len(team)), key=lambda i: math.dist(team[i].position, target_ball))
    if carrier and carrier[0] == side:
        pursuer = carrier[1]
    targets = [target_ball] * len(team)
    kick = None
    if kind == "support":
        for i, body in enumerate(team):
            if i == pursuer:
                continue
            lateral = (1 if i % 2 else -1) * (1 + i // 2) * 1.8
            forward = (3 + i // 4 * 2) * attack
            tx = target_ball[0] + forward * (1 if carrier and carrier[0] == side else -1)
            ty = (target_ball[1] + body.position[1]) / 2 + lateral
            targets[i] = min(config.pitch_length, max(0, tx)), min(config.pitch_width, max(0, ty))

    if carrier and carrier[0] == side:
        body = team[pursuer]
        targets[pursuer] = goal
        near_goal = abs(body.position[0] - goal[0]) < config.pitch_length * 0.28
        if near_goal:
            kick = Kick("shot", (goal[0] + attack, goal[1]))
        elif kind == "support":
            options = [p for i, p in enumerate(team) if i != pursuer and
                       attack * (p.position[0] - body.position[0]) > 2 and
                       min(math.dist(p.position, q.position) for q in other) > 1.6]
            if options:
                receiver = max(options, key=lambda p: attack * p.position[0])
                kick = Kick("pass", receiver.position)
    actions = tuple(steer(p, t, params.max_speed, params.max_acceleration, config.time_step)
                    for p, t in zip(team, targets))
    return actions, kick

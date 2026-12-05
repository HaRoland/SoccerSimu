#include "game.hpp"

#include <algorithm>
#include <cmath>
#include <istream>
#include <limits>
#include <stdexcept>
#include <string>

namespace space {
namespace {
Vec2 operator+(Vec2 a, Vec2 b) { return {a.x + b.x, a.y + b.y}; }
Vec2 operator-(Vec2 a, Vec2 b) { return {a.x - b.x, a.y - b.y}; }
Vec2 operator*(double s, Vec2 a) { return {s * a.x, s * a.y}; }
double dot(Vec2 a, Vec2 b) { return a.x * b.x + a.y * b.y; }
double norm(Vec2 a) { return std::hypot(a.x, a.y); }
bool finite(Vec2 a) { return std::isfinite(a.x) && std::isfinite(a.y); }
double clamp(double x, double lo, double hi) { return std::max(lo, std::min(x, hi)); }
Vec2 limit(Vec2 a, double radius) {
    const double length = norm(a);
    return length > radius ? (radius / length) * a : a;
}
Vec2 unit(Vec2 a) {
    const double length = norm(a);
    return length > 0 ? (1.0 / length) * a : Vec2{0, 0};
}

bool valid(const PlayerParams& p) {
    return std::isfinite(p.maxSpeed) && p.maxSpeed > 0 &&
           std::isfinite(p.maxAcceleration) && p.maxAcceleration > 0 &&
           std::isfinite(p.bodyRadius) && p.bodyRadius > 0;
}

void validate(const GameConfig& c) {
    const double margin = c.targetRadius + c.contestMargin;
    if (!std::isfinite(c.pitchLength) || !std::isfinite(c.pitchWidth) ||
        !std::isfinite(c.timeStep) || c.timeStep <= 0 ||
        !std::isfinite(c.targetRadius) || c.targetRadius <= 0 ||
        !std::isfinite(c.contestMargin) || c.contestMargin < 0 ||
        !(c.pitchLength > 2 * margin && c.pitchWidth > 2 * margin) ||
        !valid(c.playerA) || !valid(c.playerB) ||
        !(norm({c.pitchLength, c.pitchWidth}) > c.playerA.bodyRadius + c.playerB.bodyRadius) ||
        c.holdFramesRequired == 0 || c.maxSteps == 0 ||
        c.holdFramesRequired > c.maxSteps) {
        throw std::invalid_argument("invalid game configuration");
    }
}

unsigned frames(double duration, double dt) {
    if (!(duration > 0 && dt > 0)) throw std::invalid_argument("invalid duration or time step");
    const double ratio = duration / dt;
    // Avoid an extra frame when division rounds just above an integer.
    const double count = std::ceil(std::nextafter(ratio, 0.0));
    if (!(count >= 1 && count <= std::numeric_limits<unsigned>::max()))
        throw std::invalid_argument("duration is out of range");
    return static_cast<unsigned>(count);
}

struct VelocityDomain {
    Vec2 lo, hi;
    double speed;

    Vec2 project(Vec2 v) const {
        const auto at = [&](double scale) {
            return Vec2{clamp(scale * v.x, lo.x, hi.x), clamp(scale * v.y, lo.y, hi.y)};
        };
        const Vec2 boxed = at(1);
        if (norm(boxed) <= speed) return boxed;
        double low = 0, high = 1;
        for (int i = 0; i < 56; ++i) {
            const double mid = (low + high) / 2;
            if (norm(at(mid)) <= speed) low = mid;
            else high = mid;
        }
        return at(low);
    }
};

VelocityDomain domain(Vec2 p, const PlayerParams& player, const GameConfig& c) {
    const double dt = c.timeStep;
    return {{-p.x / dt, -p.y / dt},
            {(c.pitchLength - p.x) / dt, (c.pitchWidth - p.y) / dt}, player.maxSpeed};
}

Vec2 predict(const PlayerState& p, Action a, const PlayerParams& params, double dt) {
    a = {clamp(a.x, -1, 1), clamp(a.y, -1, 1)};
    return limit(p.velocity + (dt * params.maxAcceleration) * limit(a, 1), params.maxSpeed);
}

double sweptDistance(Vec2 relative, Vec2 delta) {
    const double lengthSquared = dot(delta, delta);
    const double t = lengthSquared > 0 ? clamp(-dot(relative, delta) / lengthSquared, 0, 1) : 0;
    return norm(relative + t * delta);
}

void resolveContact(Vec2 relative, double radius, double dt,
                    const VelocityDomain& a, const VelocityDomain& b,
                    Vec2 predictedA, Vec2 predictedB, Vec2& va, Vec2& vb) {
    if (sweptDistance(relative, dt * (va - vb)) >= radius) return;

    // The separating plane at the start of the step prevents swept overlap.
    const Vec2 normal = unit(relative);
    const double bound = std::min(0.0, (radius - norm(relative)) / dt);
    if (dot(normal, va - vb) >= bound) return;
    const auto shifted = [&](double multiplier) {
        va = a.project(predictedA + multiplier * normal);
        vb = b.project(predictedB - multiplier * normal);
        return dot(normal, va - vb);
    };
    double low = 0, high = std::max({1.0, a.speed, b.speed});
    for (int i = 0; i < 48 && shifted(high) < bound; ++i) high *= 2;
    if (shifted(high) < bound) {
        // At degenerate wall contact zero velocity is always feasible.
        va = vb = {0, 0};
        return;
    }
    for (int i = 0; i < 56; ++i) {
        const double mid = (low + high) / 2;
        if (shifted(mid) >= bound) high = mid;
        else low = mid;
    }
    shifted(high);
}

bool occupies(Vec2 me, Vec2 other, const TargetSpec& target) {
    return norm(me - target.center) <= target.radius &&
           norm(other - target.center) > target.radius + target.contestMargin;
}

double uniform(std::mt19937& rng) {
    // Fixed conversion, independent of the standard library distribution implementation.
    return static_cast<double>(rng()) / 4294967296.0;
}

Vec2 randomVelocity(std::mt19937& rng, double maxSpeed) {
    const double speed = maxSpeed * uniform(rng);
    const double angle = 2 * std::acos(-1.0) * uniform(rng);
    return {speed * std::cos(angle), speed * std::sin(angle)};
}

bool validPlayer(const PlayerState& p, const PlayerParams& params, const GameConfig& c) {
    return finite(p.position) && finite(p.velocity) &&
           p.position.x >= 0 && p.position.x <= c.pitchLength &&
           p.position.y >= 0 && p.position.y <= c.pitchWidth &&
           norm(p.velocity) <= params.maxSpeed * (1 + 1e-12);
}

void validateState(const GameState& s, const GameConfig& c) {
    const auto& t = s.target;
    if (!finite(t.center) || !std::isfinite(t.radius) || t.radius <= 0 ||
        !std::isfinite(t.contestMargin) || t.contestMargin < 0 ||
        t.center.x < 0 || t.center.x > c.pitchLength ||
        t.center.y < 0 || t.center.y > c.pitchWidth ||
        t.holdFramesRequired == 0 || s.remainingSteps > c.maxSteps ||
        !validPlayer(s.playerA, c.playerA, c) || !validPlayer(s.playerB, c.playerB, c) ||
        norm(s.playerA.position - s.playerB.position) + 1e-10 <
            c.playerA.bodyRadius + c.playerB.bodyRadius ||
        s.playerA.holdFrames >= t.holdFramesRequired ||
        s.playerB.holdFrames >= t.holdFramesRequired ||
        (s.playerA.holdFrames > 0 && !occupies(s.playerA.position, s.playerB.position, t)) ||
        (s.playerB.holdFrames > 0 && !occupies(s.playerB.position, s.playerA.position, t))) {
        throw std::invalid_argument("invalid nonterminal game state");
    }
}

double reward(TerminalReason reason) {
    if (reason == TerminalReason::AWin) return 1;
    if (reason == TerminalReason::BWin) return -1;
    return 0;
}
} // namespace

GameConfig loadConfig(std::istream& input) {
    GameConfig c{};
    double duration = 0, hold = 0;
    // Fixed-order numeric file. The distributed config documents the fields.
    if (!(input >> c.pitchLength >> c.pitchWidth >> c.timeStep >> duration
                >> c.playerA.maxSpeed >> c.playerA.maxAcceleration >> c.playerA.bodyRadius
                >> c.playerB.maxSpeed >> c.playerB.maxAcceleration >> c.playerB.bodyRadius
                >> c.targetRadius >> c.contestMargin >> hold))
        throw std::invalid_argument("could not read game configuration");
    std::string extra;
    if (input >> extra) throw std::invalid_argument("extra data in game configuration");
    c.maxSteps = frames(duration, c.timeStep);
    c.holdFramesRequired = frames(hold, c.timeStep);
    validate(c);
    return c;
}

GameState reset(const GameConfig& c, unsigned seed) {
    validate(c);
    std::mt19937 rng(seed);
    const double m = c.targetRadius + c.contestMargin;
    const TargetSpec target{{m + (c.pitchLength - 2*m) * uniform(rng),
                             m + (c.pitchWidth - 2*m) * uniform(rng)},
                             c.targetRadius, c.contestMargin, c.holdFramesRequired};
    for (int attempt = 0; attempt < 100000; ++attempt) {
        const Vec2 a{c.pitchLength * uniform(rng), c.pitchWidth * uniform(rng)};
        const Vec2 b{c.pitchLength * uniform(rng), c.pitchWidth * uniform(rng)};
        if (norm(a - b) < c.playerA.bodyRadius + c.playerB.bodyRadius ||
            occupies(a, b, target) || occupies(b, a, target)) continue;
        return {{a, randomVelocity(rng, c.playerA.maxSpeed), 0},
                {b, randomVelocity(rng, c.playerB.maxSpeed), 0},
                target, c.maxSteps, TerminalReason::None};
    }
    throw std::runtime_error("could not sample a feasible initial state");
}

StepResult step(const GameState& s, Action actionA, Action actionB, const GameConfig& c) {
    validate(c);
    if (s.terminal != TerminalReason::None || s.remainingSteps == 0)
        throw std::invalid_argument("cannot step a terminal state");
    if (!finite(actionA) || !finite(actionB)) throw std::invalid_argument("non-finite action");
    validateState(s, c);
    GameState next = s;
    const auto a = domain(s.playerA.position, c.playerA, c);
    const auto b = domain(s.playerB.position, c.playerB, c);
    const auto pa = predict(s.playerA, actionA, c.playerA, c.timeStep);
    const auto pb = predict(s.playerB, actionB, c.playerB, c.timeStep);
    auto va = a.project(pa);
    auto vb = b.project(pb);
    resolveContact(s.playerA.position - s.playerB.position,
                   c.playerA.bodyRadius + c.playerB.bodyRadius, c.timeStep, a, b, pa, pb, va, vb);
    const auto moved = [&](Vec2 p, Vec2 v) {
        const Vec2 q = p + c.timeStep * v;
        return Vec2{clamp(q.x, 0, c.pitchLength), clamp(q.y, 0, c.pitchWidth)};
    };
    next.playerA.velocity = va;
    next.playerB.velocity = vb;
    next.playerA.position = moved(s.playerA.position, va);
    next.playerB.position = moved(s.playerB.position, vb);
    const auto ap = next.playerA.position;
    const auto bp = next.playerB.position;
    next.playerA.holdFrames = occupies(ap, bp, s.target) ? s.playerA.holdFrames + 1 : 0;
    next.playerB.holdFrames = occupies(bp, ap, s.target) ? s.playerB.holdFrames + 1 : 0;
    --next.remainingSteps;
    if (next.playerA.holdFrames >= s.target.holdFramesRequired) next.terminal = TerminalReason::AWin;
    else if (next.playerB.holdFrames >= s.target.holdFramesRequired) next.terminal = TerminalReason::BWin;
    else if (next.remainingSteps == 0) next.terminal = TerminalReason::Draw;
    const double value = reward(next.terminal);
    return {next, value, -value, next.terminal != TerminalReason::None, next.terminal};
}

std::vector<double> getObservation(const GameState& s, const GameConfig& c, bool isA) {
    const auto& me = isA ? s.playerA : s.playerB;
    const auto& other = isA ? s.playerB : s.playerA;
    const auto& myParams = isA ? c.playerA : c.playerB;
    const auto& theirParams = isA ? c.playerB : c.playerA;
    const double speed = std::max(c.playerA.maxSpeed, c.playerB.maxSpeed);
    const double acceleration = std::max(c.playerA.maxAcceleration, c.playerB.maxAcceleration);
    const double length = std::min(c.pitchLength, c.pitchWidth);
    const double hold = s.target.holdFramesRequired;
    return {me.position.x / c.pitchLength, me.position.y / c.pitchWidth,
            me.velocity.x / speed, me.velocity.y / speed,
            other.position.x / c.pitchLength, other.position.y / c.pitchWidth,
            other.velocity.x / speed, other.velocity.y / speed,
            s.target.center.x / c.pitchLength, s.target.center.y / c.pitchWidth,
            s.target.radius / length, s.target.contestMargin / length,
            me.holdFrames / hold, other.holdFrames / hold,
            double(s.remainingSteps) / c.maxSteps,
            myParams.maxSpeed / speed, myParams.maxAcceleration / acceleration, myParams.bodyRadius / length,
            theirParams.maxSpeed / speed, theirParams.maxAcceleration / acceleration, theirParams.bodyRadius / length,
            hold / c.maxSteps};
}

Action baselineAction(Baseline baseline, const GameState& s, const GameConfig& c,
                      bool isA, std::mt19937& rng) {
    const auto& me = isA ? s.playerA : s.playerB;
    const auto& params = isA ? c.playerA : c.playerB;
    const auto offset = s.target.center - me.position;
    if (baseline == Baseline::Random) return {2 * uniform(rng) - 1, 2 * uniform(rng) - 1};
    if (baseline == Baseline::Greedy) return unit(offset);

    // Minimum-time interception in the unbounded, continuous double-integrator
    // relaxation. The simulator still enforces speed, wall, and contact constraints.
    if (norm(offset) <= s.target.radius) {
        return limit((-1 / (params.maxAcceleration * c.timeStep)) * me.velocity, 1);
    }
    const auto gap = [&](double t) {
        return norm(offset - t * me.velocity) - s.target.radius - 0.5 * params.maxAcceleration * t * t;
    };
    // The reachable disk can enter, exit and later re-enter the target.
    // Search chronologically rather than assuming reachability is monotone.
    double low = 0, high = c.timeStep / 8;
    const double end = 2 * (norm(me.velocity) +
        std::sqrt(norm(me.velocity) * norm(me.velocity) + params.maxAcceleration * norm(offset))) /
        params.maxAcceleration;
    while (high < end && gap(high) > 0) {
        low = high;
        high = std::min(end, high + std::min(c.timeStep / 8, 0.1 * high));
    }
    for (int i = 0; i < 40; ++i) {
        const double mid = (low + high) / 2;
        if (gap(mid) <= 0) high = mid;
        else low = mid;
    }
    return unit(offset - high * me.velocity);
}

std::vector<PlayerState> advancePlayers(const std::vector<PlayerState>& players,
                                        const std::vector<Action>& actions,
                                        const std::vector<PlayerParams>& params,
                                        const GameConfig& c) {
    validate(c);
    if (players.empty() || players.size() != actions.size() || players.size() != params.size())
        throw std::invalid_argument("one action and parameter set per player are required");
    const double dt = c.timeStep;
    std::vector<VelocityDomain> domains;
    std::vector<Vec2> velocities;
    for (std::size_t i = 0; i < players.size(); ++i) {
        if (!valid(params[i]) || !validPlayer(players[i], params[i], c) || !finite(actions[i]))
            throw std::invalid_argument("invalid player state or action");
        domains.push_back(domain(players[i].position, params[i], c));
        velocities.push_back(domains[i].project(predict(players[i], actions[i], params[i], dt)));
        for (std::size_t j = 0; j < i; ++j) {
            if (norm(players[i].position - players[j].position) + 1e-10 <
                params[i].bodyRadius + params[j].bodyRadius)
                throw std::invalid_argument("players overlap at the start of the step");
        }
    }

    bool clear = false;
    for (int pass = 0; pass < 16 && !clear; ++pass) {
        clear = true;
        for (std::size_t i = 0; i < players.size(); ++i) {
            for (std::size_t j = 0; j < i; ++j) {
                const Vec2 relative = players[i].position - players[j].position;
                const double radius = params[i].bodyRadius + params[j].bodyRadius;
                if (sweptDistance(relative, dt * (velocities[i] - velocities[j])) + 1e-10 >= radius)
                    continue;
                clear = false;
                const Vec2 vi = velocities[i];
                const Vec2 vj = velocities[j];
                resolveContact(relative, radius, dt, domains[i], domains[j], vi, vj,
                               velocities[i], velocities[j]);
            }
        }
    }
    // A finite projection budget preserves determinism. Zero motion is feasible
    // if a dense chain of simultaneous contacts does not settle within it.
    if (!clear) std::fill(velocities.begin(), velocities.end(), Vec2{0, 0});

    auto next = players;
    for (std::size_t i = 0; i < players.size(); ++i) {
        next[i].velocity = velocities[i];
        const Vec2 p = players[i].position + dt * velocities[i];
        next[i].position = {clamp(p.x, 0, c.pitchLength), clamp(p.y, 0, c.pitchWidth)};
    }
    return next;
}

const char* name(TerminalReason reason) {
    switch (reason) {
        case TerminalReason::AWin: return "AWin";
        case TerminalReason::BWin: return "BWin";
        case TerminalReason::Draw: return "Draw";
        case TerminalReason::None: return "None";
    }
    return "Unknown";
}
} // namespace space

#include "game.hpp"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <sstream>
#include <stdexcept>

using namespace space;

namespace {
void check(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

bool close(double a, double b, double eps = 1e-9) { return std::abs(a - b) <= eps; }
double norm(Vec2 v) { return std::hypot(v.x, v.y); }

GameConfig config() {
    std::istringstream input("20 14 .1 5 7 5 .35 7 5 .35 1 .5 .3");
    return loadConfig(input);
}

GameState setup(Vec2 a, Vec2 b, unsigned remaining = 8) {
    return {{a, {0, 0}, 0}, {b, {0, 0}, 0}, {{10, 7}, 1, .5, 3},
            remaining, TerminalReason::None};
}

void occupancy() {
    const auto c = config();
    check(c.maxSteps == 50 && c.holdFramesRequired == 3, "duration conversion");
    auto s = setup({8.95, 7}, {12, 7}, 3);
    s.playerA.velocity = {0.5, 0};
    auto r = step(s, {1, 0}, {0, 0}, c);
    check(!r.terminated && r.rewardA == 0 && r.nextState.playerA.holdFrames == 1, "enter target");
    r = step(r.nextState, {0, 0}, {0, 0}, c);
    check(!r.terminated && r.nextState.playerA.holdFrames == 2, "sustain occupancy");
    r = step(r.nextState, {0, 0}, {0, 0}, c);
    check(r.terminated && r.reason == TerminalReason::AWin && r.rewardA == 1 &&
          r.rewardB == -1 && r.nextState.remainingSteps == 0, "last-step success");

    s = setup({10, 7}, {11.5, 7}, 1);
    r = step(s, {0, 0}, {0, 0}, c);
    check(r.reason == TerminalReason::Draw && r.nextState.playerA.holdFrames == 0, "buffer boundary");

    s = setup({10, 7}, {11.6, 7});
    s.playerA.holdFrames = 2;
    s.playerB.velocity = {-2, 0};
    r = step(s, {0, 0}, {0, 0}, c);
    check(r.nextState.playerA.holdFrames == 0 && !r.terminated, "interrupt occupancy");

    s = setup({12, 7}, {11, 7}, 1);
    s.playerB.holdFrames = 2;
    r = step(s, {0, 0}, {0, 0}, c);
    check(r.reason == TerminalReason::BWin && r.rewardA == -1 && r.rewardB == 1, "B win");
    bool rejected = false;
    try { step(r.nextState, {0, 0}, {0, 0}, c); }
    catch (const std::invalid_argument&) { rejected = true; }
    check(rejected, "terminal step rejected");
}

void movement() {
    auto c = config();
    auto s = setup({2, 2}, {18, 12});
    auto r = step(s, {1, 1}, {0, 0}, c);
    check(close(norm(r.nextState.playerA.velocity), 0.5), "acceleration circle");
    check(close(r.nextState.playerA.position.x, 2 + 0.05 / std::sqrt(2.0)), "semi-implicit position");
    s.playerA.velocity = {7, 0};
    r = step(s, {1, 1}, {0, 0}, c);
    check(close(norm(r.nextState.playerA.velocity), 7), "speed cap");
    s.playerA.position = {0.05, 2};
    s.playerA.velocity = {-2, 3};
    r = step(s, {0, 0}, {0, 0}, c);
    check(close(r.nextState.playerA.position.x, 0) && close(r.nextState.playerA.velocity.y, 3),
          "wall keeps tangent velocity");

    c.timeStep = 1;
    s = setup({4, 4}, {6, 4});
    s.playerA.velocity = {2, 0};
    s.playerB.velocity = {-2, 0};
    r = step(s, {0, 0}, {0, 0}, c);
    check(close(r.nextState.playerB.position.x - r.nextState.playerA.position.x, .7),
          "no swept crossing despite feasible tentative endpoints");
    check(close((r.nextState.playerA.position.x + r.nextState.playerB.position.x) / 2, 5),
          "symmetric contact correction");

    s = setup({0, 0}, {0.7, 0});
    s.playerA.velocity = {2, 2};
    s.playerB.velocity = {-3, 2};
    r = step(s, {0, 0}, {0, 0}, c);
    check(close(r.nextState.playerA.position.x, 0) && close(r.nextState.playerB.position.x, .7) &&
          close(r.nextState.playerA.position.y, 2), "wall and contact");

    for (double dt : {0.1, 0.05, 0.025}) {
        c.timeStep = dt;
        auto trajectory = setup({2, 2}, {18, 12}, 50);
        for (int i = 0; i < std::lround(1 / dt); ++i)
            trajectory = step(trajectory, {1, 0}, {0, 0}, c).nextState;
        check(close(trajectory.playerA.position.x - 4.5, 2.5 * dt),
              "first-order convergence under constant acceleration");
    }
}

void repeatabilityAndConstraints() {
    const auto c = config();
    for (unsigned seed = 0; seed < 200; ++seed) {
        auto s = reset(c, seed);
        check(getObservation(s, c, true) == getObservation(reset(c, seed), c, true), "seed reset");
        const auto a = getObservation(s, c, true);
        const auto b = getObservation(s, c, false);
        check(a.size() == 22 && a[0] == b[4] && a[12] == b[13], "role observations");
        std::mt19937 rng(seed);
        while (s.terminal == TerminalReason::None) {
            const auto aa = baselineAction(Baseline::Random, s, c, true, rng);
            const auto ab = baselineAction(Baseline::Random, s, c, false, rng);
            const auto r = step(s, aa, ab, c);
            const auto next = getObservation(r.nextState, c, true);
            check(next == getObservation(step(s, aa, ab, c).nextState, c, true), "deterministic step");
            std::swap(s.playerA, s.playerB);
            const auto swapped = step(s, ab, aa, c);
            check(next == getObservation(swapped.nextState, c, false) && r.rewardA == -swapped.rewardA,
                  "role symmetry");
            std::swap(s.playerA, s.playerB);
            const auto& a0 = s.playerA.position;
            const auto& b0 = s.playerB.position;
            const auto& a1 = r.nextState.playerA.position;
            const auto& b1 = r.nextState.playerB.position;
            const Vec2 start{a0.x - b0.x, a0.y - b0.y};
            const Vec2 end{a1.x - b1.x, a1.y - b1.y};
            const Vec2 d{end.x - start.x, end.y - start.y};
            const double dd = d.x*d.x + d.y*d.y;
            const double t = dd > 0 ? std::max(0.0, std::min(1.0, -(start.x*d.x + start.y*d.y)/dd)) : 0;
            check(norm({start.x + t*d.x, start.y + t*d.y}) >= .7 - 1e-10, "swept non-overlap");
            for (const auto& p : {r.nextState.playerA, r.nextState.playerB}) {
                check(p.position.x >= 0 && p.position.x <= c.pitchLength &&
                      p.position.y >= 0 && p.position.y <= c.pitchWidth &&
                      norm(p.velocity) <= c.playerA.maxSpeed + 1e-10, "kinematic bounds");
            }
            s = r.nextState;
        }
    }
}
}

int main() {
    try {
        occupancy();
        movement();
        repeatabilityAndConstraints();
        std::cout << "C++ checks passed\n";
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}

#ifndef SPACE_GAME_HPP
#define SPACE_GAME_HPP

#include <iosfwd>
#include <random>
#include <vector>

namespace space {
struct Vec2 { double x, y; };
using Action = Vec2;
struct PlayerParams { double maxSpeed, maxAcceleration, bodyRadius; };
struct PlayerState { Vec2 position, velocity; unsigned holdFrames; };
struct TargetSpec { Vec2 center; double radius, contestMargin; unsigned holdFramesRequired; };
enum class TerminalReason { None, AWin, BWin, Draw };

struct GameConfig {
    double pitchLength, pitchWidth, timeStep;
    unsigned maxSteps;
    PlayerParams playerA, playerB;
    double targetRadius, contestMargin;
    unsigned holdFramesRequired;
};

struct GameState {
    PlayerState playerA, playerB;
    TargetSpec target;
    unsigned remainingSteps;
    TerminalReason terminal;
};

struct StepResult {
    GameState nextState;
    double rewardA, rewardB;
    bool terminated;
    TerminalReason reason;
};

enum class Baseline { Random, Greedy, ArrivalTime };

GameConfig loadConfig(std::istream& input);
GameState reset(const GameConfig& config, unsigned seed);
StepResult step(const GameState& state, Action actionA, Action actionB,
                const GameConfig& config);
std::vector<double> getObservation(const GameState& state, const GameConfig& config,
                                   bool isPlayerA);
Action baselineAction(Baseline baseline, const GameState& state, const GameConfig& config,
                      bool isPlayerA, std::mt19937& rng);
std::vector<PlayerState> advancePlayers(const std::vector<PlayerState>& players,
                                        const std::vector<Action>& actions,
                                        const std::vector<PlayerParams>& params,
                                        const GameConfig& config);
const char* name(TerminalReason reason);
}
#endif

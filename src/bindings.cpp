#include "game.hpp"

#include <fstream>
#include <stdexcept>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace py = pybind11;
using namespace space;

PYBIND11_MODULE(space_core, m) {
    py::class_<Vec2>(m, "Vec2")
        .def(py::init([](double x, double y) { return Vec2{x, y}; }))
        .def_readwrite("x", &Vec2::x).def_readwrite("y", &Vec2::y);
    py::class_<PlayerParams>(m, "PlayerParams")
        .def_readwrite("max_speed", &PlayerParams::maxSpeed)
        .def_readwrite("max_acceleration", &PlayerParams::maxAcceleration)
        .def_readwrite("body_radius", &PlayerParams::bodyRadius);
    py::class_<PlayerState>(m, "PlayerState")
        .def(py::init([](Vec2 p, Vec2 v) { return PlayerState{p, v, 0}; }))
        .def_readwrite("position", &PlayerState::position)
        .def_readwrite("velocity", &PlayerState::velocity)
        .def_readwrite("hold_frames", &PlayerState::holdFrames);
    py::class_<TargetSpec>(m, "TargetSpec")
        .def_readwrite("center", &TargetSpec::center)
        .def_readwrite("radius", &TargetSpec::radius)
        .def_readwrite("contest_margin", &TargetSpec::contestMargin)
        .def_readwrite("hold_frames_required", &TargetSpec::holdFramesRequired);
    py::enum_<TerminalReason>(m, "TerminalReason")
        .value("NONE", TerminalReason::None).value("A_WIN", TerminalReason::AWin)
        .value("B_WIN", TerminalReason::BWin).value("DRAW", TerminalReason::Draw);
    py::class_<GameConfig>(m, "GameConfig")
        .def_readwrite("pitch_length", &GameConfig::pitchLength)
        .def_readwrite("pitch_width", &GameConfig::pitchWidth)
        .def_readwrite("time_step", &GameConfig::timeStep)
        .def_readwrite("max_steps", &GameConfig::maxSteps)
        .def_readwrite("player_a", &GameConfig::playerA)
        .def_readwrite("player_b", &GameConfig::playerB)
        .def_readwrite("target_radius", &GameConfig::targetRadius)
        .def_readwrite("contest_margin", &GameConfig::contestMargin)
        .def_readwrite("hold_frames_required", &GameConfig::holdFramesRequired);
    py::class_<GameState>(m, "GameState")
        .def_readwrite("player_a", &GameState::playerA)
        .def_readwrite("player_b", &GameState::playerB)
        .def_readwrite("target", &GameState::target)
        .def_readwrite("remaining_steps", &GameState::remainingSteps)
        .def_readwrite("terminal", &GameState::terminal);
    py::class_<StepResult>(m, "StepResult")
        .def_readonly("next_state", &StepResult::nextState)
        .def_readonly("reward_a", &StepResult::rewardA)
        .def_readonly("reward_b", &StepResult::rewardB)
        .def_readonly("terminated", &StepResult::terminated)
        .def_readonly("reason", &StepResult::reason);
    py::enum_<Baseline>(m, "Baseline")
        .value("RANDOM", Baseline::Random).value("GREEDY", Baseline::Greedy)
        .value("ARRIVAL_TIME", Baseline::ArrivalTime);
    py::class_<std::mt19937>(m, "Rng").def(py::init<unsigned>());
    m.def("load_config", [](const std::string& path) {
        std::ifstream input(path);
        if (!input) throw std::runtime_error("could not open configuration");
        return loadConfig(input);
    });
    m.def("reset", &reset);
    m.def("step", &step);
    m.def("advance_players", &advancePlayers);
    m.def("observation", &getObservation);
    m.def("baseline_action", &baselineAction);
}

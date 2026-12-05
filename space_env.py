"""Two-action, Gymnasium-style adapter over the C++ environment."""

from pathlib import Path
import secrets

import numpy as np

import space_core as core


class SpaceEnv:
    def __init__(self, config_path=None):
        if config_path is None:
            config_path = Path(__file__).with_name("config.txt")
        self.config = core.load_config(str(config_path))
        self._state = None

    def _observations(self):
        return {
            "A": np.asarray(core.observation(self._state, self.config, True), dtype=np.float32),
            "B": np.asarray(core.observation(self._state, self.config, False), dtype=np.float32),
        }

    @staticmethod
    def _action(values):
        action = np.asarray(values, dtype=np.float64)
        if action.shape != (2,) or not np.all(np.isfinite(action)):
            raise ValueError("each action must be a finite two-element vector")
        return core.Vec2(*action)

    def reset(self, *, seed=None):
        if seed is None:
            seed = secrets.randbits(32)
        self._state = core.reset(self.config, seed)
        return self._observations(), {"seed": seed}

    def step(self, action_a, action_b):
        if self._state is None or self._state.terminal != core.TerminalReason.NONE:
            raise RuntimeError("reset the environment before stepping")
        result = core.step(self._state, self._action(action_a), self._action(action_b), self.config)
        self._state = result.next_state
        # The time limit belongs to the game's payoff and is intrinsic termination.
        info = {"reward_B": result.reward_b, "terminal_result": result.reason.name}
        return self._observations(), result.reward_a, result.terminated, False, info

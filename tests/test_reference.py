from pathlib import Path
import unittest

import numpy as np

import space_core as core
from space_env import SpaceEnv
from reference.run import reference_state, run_baselines
from reference.solve import action_grid, matrix_game, radial_hji, solve_game


class ReferenceTests(unittest.TestCase):
    def setUp(self):
        self.config = core.load_config(str(Path(__file__).resolve().parents[1] / "config.txt"))

    def test_mixed_equilibrium(self):
        eq = matrix_game(np.array([[1, -1], [-1, 1]], dtype=float))
        np.testing.assert_allclose(eq.a, [0.5, 0.5])
        np.testing.assert_allclose(eq.b, [0.5, 0.5])
        self.assertAlmostEqual(eq.value, 0)
        self.assertLess(eq.gap, 1e-8)

    def test_dp_wins_and_draw(self):
        for dimension in (1, 2):
            state = reference_state(self.config, dimension)
            state.player_a.position = state.target.center
            state.player_a.hold_frames = 2
            state.remaining_steps = 1
            eq, _, _ = solve_game(state, self.config, action_grid(dimension))
            self.assertEqual(eq.value, 1)
            state.player_a.hold_frames = 0
            eq, _, _ = solve_game(state, self.config, action_grid(dimension))
            self.assertEqual(eq.value, 0)
            with self.assertRaises(RuntimeError):
                solve_game(state, self.config, action_grid(dimension), max_transitions=1)

    def test_contested_multistep_reference(self):
        state = reference_state(self.config, 1)
        eq, states, _ = solve_game(state, self.config, action_grid(1))
        self.assertEqual(eq.value, 1)
        self.assertGreater(states, 1)
        fixed_wait, _, _ = solve_game(state, self.config, [(0, 0)])
        self.assertEqual(fixed_wait.value, 0)

    def test_hji_converges_and_obeys_exchange_symmetry(self):
        _, coarse, exact_coarse = radial_hji(4, 40, 1, 30, 1.1, 0.8)
        _, fine, exact_fine = radial_hji(4, 320, 1, 240, 1.1, 0.8)
        coarse_error = np.max(np.abs(coarse - exact_coarse))
        fine_error = np.max(np.abs(fine - exact_fine))
        self.assertLess(fine_error, 0.04)
        self.assertLess(fine_error, coarse_error)
        _, symmetric, _ = radial_hji(4, 40, 1, 30, 1, 1)
        np.testing.assert_allclose(symmetric, -symmetric.T, atol=1e-12)

    def test_env_step_and_intrinsic_time_limit(self):
        env = SpaceEnv()
        env.config.max_steps = 3
        obs, info = env.reset(seed=7)
        self.assertEqual(info["seed"], 7)
        self.assertEqual(obs["A"].shape, (22,))
        self.assertEqual(obs["B"].dtype, np.float32)
        for _ in range(3):
            _, reward, terminated, truncated, info = env.step([0, 0], [0, 0])
        self.assertTrue(terminated)
        self.assertFalse(truncated)
        self.assertEqual(reward, -info["reward_B"])
        self.assertEqual(info["terminal_result"], "DRAW")
        with self.assertRaises(RuntimeError):
            env.step([0, 0], [0, 0])

    def test_reproducible_rollouts(self):
        result = run_baselines(self.config, 20, "greedy", "arrival")
        self.assertEqual(sum(result.values()), 20)
        self.assertEqual(result, run_baselines(self.config, 20, "greedy", "arrival"))


if __name__ == "__main__":
    unittest.main()

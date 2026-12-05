import importlib.util
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest


@unittest.skipUnless(importlib.util.find_spec("torch"), "install requirements-learning.txt")
class LearningTests(unittest.TestCase):
    def test_checkpoint_resume_matches_uninterrupted_training(self):
        import torch

        from learning.evaluate import BaselinePolicy, NeuralPolicy, evaluate, reference_gap
        from learning.ppo import Settings, Trainer

        torch.set_num_threads(1)
        trainer = Trainer("config.txt", Settings(episodes=2, epochs=1))
        trainer.update()
        with TemporaryDirectory() as folder:
            path = Path(folder) / "checkpoint.pt"
            trainer.save(path)
            resumed = Trainer.restore(path, "config.txt")
        self.assertEqual(trainer.update(), resumed.update())
        for a, b in zip(trainer.model.parameters(), resumed.model.parameters()):
            self.assertTrue(torch.equal(a, b))

        policy = NeuralPolicy(resumed.model)
        baseline = BaselinePolicy("greedy")
        results = evaluate(resumed.env.config, policy, baseline, [1000, 1001])
        self.assertEqual(4, results["wins"] + results["losses"] + results["draws"])
        self.assertEqual(results, evaluate(resumed.env.config, policy, baseline, [1000, 1001]))
        reference = reference_gap(resumed.env.config, policy)
        self.assertLessEqual(reference["lower"], reference["policy_value"] + 1e-6)
        self.assertLessEqual(reference["policy_value"], reference["upper"] + 1e-6)
        self.assertAlmostEqual(reference["equilibrium"], 1.0)

    def test_psro_pool_keeps_incumbent_and_reports_independent_responses(self):
        import torch

        from learning.ppo import Settings, Trainer
        from learning.psro import run, snapshot

        torch.set_num_threads(1)
        trainer = Trainer("config.txt", Settings(episodes=1))
        initial = snapshot(trainer.model)
        rows, columns, report = run("config.txt", initial, 1, 1, 1, 2, 300)
        self.assertEqual((len(rows), len(columns)), (2, 2))
        self.assertAlmostEqual(sum(report["mix_a"]), 1)
        self.assertAlmostEqual(sum(report["mix_b"]), 1)
        self.assertLessEqual(report["matrix_saddle_gap"], 1e-7)
        self.assertNotEqual(report["validation_seeds"], report["test_seeds"])
        for original, copied in zip(trainer.model.parameters(), rows[0].model.parameters()):
            self.assertTrue(torch.equal(original, copied))
        for original, unused in zip(rows[0].model.actor_b.parameters(), rows[1].model.actor_b.parameters()):
            self.assertTrue(torch.equal(original, unused))

    def test_field_preserves_state_and_probability_mass(self):
        import numpy as np
        import torch

        from learning.field import field_samples, fit_field, scenario, target_grid
        from learning.ppo import Trainer
        from learning.psro import snapshot

        torch.set_num_threads(1)
        trainer = Trainer("config.txt")
        config = trainer.env.config
        state = scenario(config, 3100, 1, (0, 0), (0, 0))
        center = state.target.center.x, state.target.center.y
        policy = snapshot(trainer.model)
        pool = [policy], [policy], [1.0], [1.0]
        points = target_grid(config, 2, 2)
        empirical = field_samples(config, state, points, pool, 2, 211)
        np.testing.assert_array_equal(empirical, np.tile([0, 1, 0], (4, 1)))
        self.assertEqual(center, (state.target.center.x, state.target.center.y))
        checker = np.array([True, False, False, True])
        prediction = fit_field(points, empirical[checker], checker, 211)
        np.testing.assert_allclose(prediction.sum(axis=1), 1, atol=1e-6)
        self.assertTrue(np.all(prediction[:, 1] > 0.9))

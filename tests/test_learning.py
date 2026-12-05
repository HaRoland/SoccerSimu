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

import unittest

import space_core as core
from team.football import Ball, FootballState, Kick, Rules, boundary, step
from team.match import kickoff, play
from team.occupation import Body, ZERO


class FootballTests(unittest.TestCase):
    def setUp(self):
        self.config = core.load_config("config.txt")
        self.rules = Rules(drag=0)
        self.config.time_step = 0.5

    def action(self, state, kick=None):
        return step(self.config, self.rules, state, (ZERO,) * len(state.a), (ZERO,) * len(state.b), kick)

    def test_pass_and_swept_interception(self):
        a = (Body((2, 7)), Body((7, 7)))
        b = (Body((4, 9)),)
        start = FootballState(a, b, Ball((2, 7), owner=("A", 0), last_touch="A"), 2)
        result = self.action(start, Kick("pass", (7, 7)))
        self.assertEqual(result.state.ball.owner, ("A", 1))
        self.assertEqual(result.events, ("pass_A", "receive_A"))

        b = (Body((4, 7)),)
        start = FootballState(a, b, Ball((2, 7), owner=("A", 0), last_touch="A"), 2)
        result = self.action(start, Kick("pass", (7, 7)))
        self.assertEqual(result.state.ball.owner, ("B", 0))
        self.assertEqual(result.events, ("pass_A", "interception_B"))

    def test_turnover_and_goal_on_last_step(self):
        start = FootballState((Body((10, 7)),), (Body((10.8, 7)),),
                              Ball((10, 7), owner=("A", 0), last_touch="A"), 2)
        result = self.action(start)
        self.assertEqual(result.events, ("turnover_B",))
        self.assertEqual(result.state.ball.owner, ("B", 0))
        held = self.action(result.state)
        self.assertEqual(held.state.ball.owner, ("B", 0))
        self.assertEqual(held.events, ("timeout",))

        start = FootballState((Body((15, 7)),), (Body((18, 10)),),
                              Ball((15, 7), owner=("A", 0), last_touch="A"), 1)
        result = self.action(start, Kick("shot", (21, 7)))
        self.assertEqual(result.state.result, "goal_A")
        self.assertEqual(result.events, ("shot_A", "goal_A"))
        self.assertEqual(result.state.ball.position, (20, 7))

        with self.assertRaises(ValueError):
            self.action(result.state)

    def test_boundary_and_timeout(self):
        self.assertEqual(boundary(self.config, self.rules, (1, 7), (0, 7))[1], "goal_B")
        self.assertEqual(boundary(self.config, self.rules, (14, 2), (21, 2))[1], "out")
        state = FootballState((Body((15, 7)),), (Body((18, 10)),), Ball((7, 7)), 1)
        self.assertEqual(self.action(state).events, ("timeout",))
        with self.assertRaises(ValueError):
            self.action(state, Kick("pass", (8, 7)))

    def test_replay_is_deterministic(self):
        state = kickoff(self.config, 5, 12, "A")
        left = play(self.config, self.rules, state, "support", "direct")
        self.assertEqual(left, play(self.config, self.rules, state, "support", "direct"))
        self.assertGreater(len(left["frames"]), 0)

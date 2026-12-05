from itertools import combinations
from math import dist
import unittest

import space_core as core
from team.occupation import Body, TeamState, ZERO, advance, paired_trials, step


class TeamTests(unittest.TestCase):
    def setUp(self):
        self.config = core.load_config("config.txt")

    def test_team_occupation_and_contest_reset(self):
        a = (Body((9.5, 7)), Body((10.7, 7)))
        b = (Body((12, 7)), Body((12, 9)))
        state = TeamState(a, b, (10, 7), 3)
        for _ in range(3):
            state = step(self.config, state, (ZERO, ZERO), (ZERO, ZERO))
        self.assertEqual(state.result, "A")

        b = (Body((11.5, 7)), Body((12, 9)))
        state = TeamState(a, b, (10, 7), 1, hold_a=2)
        state = step(self.config, state, (ZERO, ZERO), (ZERO, ZERO))
        self.assertEqual(state.hold_a, 0)
        self.assertEqual(state.result, "draw")

    def test_many_body_swept_motion(self):
        self.config.time_step = 1
        a = (Body((4, 4), (2, 0)), Body((9, 4), (-2, 0)))
        b = (Body((6, 4), (-2, 0)), Body((7.8, 4), (0, 0)))
        next_a, next_b = advance(self.config, a, b, (ZERO, ZERO), (ZERO, ZERO))
        for i, j in combinations(range(4), 2):
            for k in range(101):
                t = k / 100
                initial = a + b
                final = next_a + next_b
                at = lambda n: tuple((1 - t) * p + t * q for p, q in zip(initial[n].position, final[n].position))
                self.assertGreaterEqual(dist(at(i), at(j)), 0.7 - 1e-9)
        self.assertEqual((next_a, next_b), advance(self.config, a, b, (ZERO, ZERO), (ZERO, ZERO)))

    def test_paired_experiments(self):
        for players in (2, 3):
            result = paired_trials(self.config, players, 3)
            self.assertEqual(sum(result.values()), 6)
            self.assertEqual(result, paired_trials(self.config, players, 3))

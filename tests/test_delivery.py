from copy import deepcopy
from dataclasses import asdict
import json
import unittest

import space_core as core
from team.delivery import digest, field, rules_for, verify_replay
from team.match import play
from team.scenarios import DEFAULT_CONFIG, SCENARIOS, decode_scenario, encode_scenario, form


class DeliveryTests(unittest.TestCase):
    def setUp(self):
        self.config = core.load_config(str(DEFAULT_CONFIG))
        self.rules = rules_for(self.config)

    def test_all_scenarios_are_reproducible_in_both_roles(self):
        for name in SCENARIOS:
            for side in ("A", "B"):
                state = form(self.config, name, 21, side)
                payload = json.loads(json.dumps(encode_scenario(state, side)))
                self.assertEqual((state, side), decode_scenario(payload, self.config))
                self.assertEqual(len(state.a), 11)
                replay = play(self.config, self.rules, state, "support", "direct")
                self.assertTrue(replay["result"])
                self.assertEqual(replay, play(self.config, self.rules, state, "support", "direct"))

    def test_replay_resimulation_checks_every_frame(self):
        state = form(self.config, "shooting", 21)
        result = play(self.config, self.rules, state, "support", "direct")
        config_hash = digest(DEFAULT_CONFIG)
        raw = {"schema": 1, "config_sha256": config_hash, "rules": asdict(self.rules), "replay": result}
        replay = json.loads(json.dumps(raw))
        self.assertEqual(verify_replay(self.config, replay, config_hash), len(result["frames"]))
        broken = deepcopy(replay)
        broken["replay"]["frames"][0]["events"].append("fake_goal")
        with self.assertRaisesRegex(ValueError, "frame 1"):
            verify_replay(self.config, broken, config_hash)
        with self.assertRaisesRegex(ValueError, "configuration"):
            verify_replay(self.config, replay, "different config")

    def test_tactical_field_compares_actions_on_identical_states(self):
        starts = [form(self.config, "progression", 3)]
        rows = list(field(self.config, self.rules, starts, "A", 2, 2))
        self.assertEqual(len(rows), 4)
        for _, _, n, win, loss, value, baseline, delta, low, high in rows:
            self.assertEqual(n, 1)
            self.assertEqual(value, win - loss)
            self.assertEqual(delta, value - baseline)
            self.assertLessEqual(low, delta)
            self.assertGreaterEqual(high, delta)
        with self.assertRaisesRegex(ValueError, "possession"):
            list(field(self.config, self.rules, [form(self.config, "transition", 3)], "A", 2, 2))

import json
import unittest

from skinguard.phase4_development import Acquisition
from skinguard.phase4_window import candidates, validate_plan, TOOLS
from skinguard.runtime import SECOND


class WindowTests(unittest.TestCase):
    def setUp(self):
        self.cases = {f"private-{i}": {"p": i/97, "truth": 1, "path": "secret"} for i in range(10)}
        self.scores = {c: r["p"] for c, r in self.cases.items()}
        self.session = Acquisition(self.scores, dict.fromkeys(TOOLS, 1), 5, lambda c, t: (.456, .47))
        self.view, self.actions = candidates(self.cases, self.scores, self.session, 3, 5)

    def test_rounding_and_observation_mask(self):
        self.assertEqual(len(self.view["slots"]), 6)
        self.assertEqual(self.view["count"], 5)
        for slot in self.view["slots"]:
            self.assertEqual(set(slot), {"slot", "base", "risk", "tools"})
            self.assertEqual(slot["base"], round(slot["base"], 2))
        case, tool = self.actions["1D"]
        self.assertEqual(tool, SECOND)
        self.session.acquire(case, tool)
        updated, actions = candidates(self.cases, self.scores, self.session, 3, 4)
        self.assertEqual(updated["slots"][0]["dino"], .46)
        self.assertNotIn("1D", actions)
        self.assertNotIn("private-", json.dumps(updated))

    def test_strict_incremental_budget(self):
        for actions, stop in [(["1D", "1M", "2D", "2M", "3D"], False), ([], True)]:
            plan = {"actions": actions, "stop": stop, "reason": "boundary"}
            self.assertEqual(validate_plan(json.dumps(plan), self.view), plan)
        for actions, stop in [(["1D", "1D"], True), (["9D"], True), (["1D"], False),
                              (["1D","1M","2D","2M","3D","3M"], False), ([], 1)]:
            with self.assertRaises(ValueError):
                validate_plan(json.dumps({"actions": actions, "stop": stop, "reason": "boundary"}), self.view)
        with self.assertRaises(ValueError):
            validate_plan('{"actions":[],"stop":false,"stop":true,"reason":"exhausted"}', self.view)

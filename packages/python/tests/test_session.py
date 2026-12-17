from pathlib import Path
import tempfile
import unittest

try:
    import torch
except ImportError:
    raise unittest.SkipTest("Session tests require the editing extra")

from wsm import WeightModel
from wsm.comparison import EditSession, Region


class SessionTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name)
        self.model = WeightModel(torch.nn.Linear(4, 8, bias=False), None)
        self.weight = self.model.weights["weight"]
        self.weight.fill_(1)
        self.regions = [Region("weight", 0, 2), Region("weight", 2, 4)]
        self.seen = []

    def evaluate(self):
        self.seen.append(self.weight.clone())
        return {"target": self.weight[0, 0].item(), "control": 1.0}

    def session(self, **kwargs):
        settings = dict(identity="model/task", history=self.path, attempts=8,
                        scales=(1.01, 0.99, 1.02, 0.98), target="target")
        settings.update(kwargs)
        return EditSession(self.model, self.evaluate, self.regions, **settings)

    def test_independent_and_stale(self):
        s = self.session()
        region = s.inspect()[0].id
        self.assertEqual(s.remaining, 8)
        for scale in (1.01, 0.99):
            s.try_edit(region, scale=scale)
            self.assertTrue(torch.all(self.weight == 1))
            self.assertTrue(torch.all(self.seen[-1][:2] == scale))
            self.assertTrue(torch.all(self.seen[-1][2:] == 1))
        other = self.session()
        with self.assertRaisesRegex(ValueError, "inspect"):
            other.try_edit(region, scale=1.01)
        self.assertEqual(other.remaining, 8)
        self.assertEqual(other.inspect()[0].scale, 1.01)
        self.assertIsNone(self.session(identity="other").inspect()[0].scale)

    def test_failure_and_invalid_inputs(self):
        s = self.session()
        rid = s.inspect()[0].id
        for scale in (0, True, 5, float("nan")):
            with self.assertRaises(ValueError):
                s.try_edit(rid, scale=scale)
        self.assertEqual(s.remaining, 8)
        with self.assertRaises(ValueError):
            EditSession(self.model, self.evaluate, [Region("weight", 0, 20)],
                        target="target", identity="bad", history=self.path, attempts=1)
        s.evaluate = lambda: 1 / 0
        with self.assertRaises(ZeroDivisionError):
            s.try_edit(rid, scale=1.01)
        self.assertTrue(torch.all(self.weight == 1))
        self.assertEqual(s.remaining, 7)
        self.assertEqual(s.records[-1]["status"], "failed")
        self.assertNotIn("metrics", s.records[-1])

    def test_budget_and_opt_in(self):
        s = self.session(attempts=3)
        probe = s.probe(s.inspect()[0].id)
        self.assertEqual(len(probe.attempts), 2)
        self.assertEqual(s.remaining, 1)
        self.assertTrue(probe.recommendation)
        result = s.refine(probe, max_attempts=4)
        self.assertEqual(result.reason, "budget")
        self.assertEqual(s.remaining, 0)
        self.assertEqual(len(self.seen), 4)
        self.assertTrue(torch.all(self.weight == 1))

    def test_plateau_needs_coverage(self):
        self.evaluate = lambda: {"target": 0}
        s = self.session()
        probe = s.probe(s.inspect()[0].id)
        result = s.refine(probe, max_attempts=6)
        self.assertEqual(result.reason, "plateau")
        self.assertGreater(s.remaining, 0)
        self.assertIn("hypothesis", result.recommendation.lower())
        self.assertTrue(torch.all(self.weight == 1))

    def test_goal_and_limits(self):
        s = self.session(goals={"target": 1.005}, limits={"control": 0})
        self.assertEqual(s.probe(s.inspect()[0].id).reason, "goal")
        self.assertEqual(s.remaining, 7)
        s = self.session(goals={"target": 1.005}, limits={"control": 0})
        s.evaluate = lambda: {"target": 2, "control": 0}
        self.assertNotEqual(s.probe(s.inspect()[0].id).reason, "goal")

    def test_cost_and_cancellation(self):
        s = self.session(cost_limit=1, cost_per_edit=2)
        self.assertEqual(s.probe(s.inspect()[0].id).reason, "budget")
        self.assertEqual(s.remaining, 8)
        s = self.session(cancelled=lambda: True)
        self.assertEqual(s.probe(s.inspect()[0].id).reason, "cancelled")
        self.assertEqual(s.remaining, 8)

    def test_activity_and_history(self):
        from wsm.comparison import read_attempts
        s = self.session(activity={self.regions[1]: 3, self.regions[0]: 1})
        self.assertEqual(s.inspect()[0].region, self.regions[1])
        s.try_edit(s.inspect()[1].id, scale=1.01)
        later = self.session()
        suggestion = later.inspect()[0]
        self.assertEqual(suggestion.region, self.regions[0])
        self.assertEqual(next(read_attempts(s.folder))["id"], suggestion.evidence)
        self.assertEqual(later.history(later.inspect()[1].id), [])
        self.assertEqual(later.history(suggestion.id)[0]["id"], suggestion.evidence)

    def test_refine_follows_progress(self):
        s = self.session()
        probe = s.probe(s.inspect()[0].id)
        result = s.refine(probe, max_attempts=1)
        self.assertEqual(result.attempts[-1]["scale"], 1.02)
        self.assertEqual(len(s.records), 3)

    def test_rollback_failure_stops(self):
        s = self.session()
        key = s.inspect()[0].id

        def replace_weight():
            self.model.model.weight = torch.nn.Parameter(torch.zeros_like(self.weight))
            return {"target": 0.5}

        s.evaluate = replace_weight
        with self.assertRaisesRegex(RuntimeError, "rollback"):
            s.try_edit(key, scale=1.01)
        self.assertFalse(s.records[-1]["restored"])
        with self.assertRaisesRegex(RuntimeError, "unavailable"):
            s.try_edit(key, scale=1.01)
        self.assertEqual(s.remaining, 7)

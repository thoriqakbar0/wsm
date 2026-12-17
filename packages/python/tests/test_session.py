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

    def test_vocab_rollback(self):
        from wsm.comparison import read_attempts
        session = self.session(attempts=1)
        session.allow_output("weight")
        updates = {0: torch.ones(4), 5: torch.full((4,), -0.25)}
        row = session.try_rows(updates, {"scope": "test"})
        self.assertEqual(row["delta"], 1)
        self.assertTrue(torch.all(self.weight == 1))
        self.assertEqual(next(read_attempts(session.folder))["rows"], [0, 5])
        self.assertEqual(session.remaining, 0)
        self.assertEqual(session.inspect()[0].gain, None)
        with self.assertRaisesRegex(RuntimeError, "budget"):
            session.try_edit(session.inspect()[0].id, scale=1.01)

    def test_vocab_failure(self):
        session = self.session()
        with self.assertRaises(ValueError):
            session.try_rows({0: torch.ones(4)}, {})
        session.allow_output("weight")
        for updates in ({}, {8: torch.ones(4)}, {0: torch.full((4,), float("nan"))}):
            with self.assertRaises(ValueError):
                session.try_rows(updates, {})
        self.assertEqual(session.remaining, 8)
        session.evaluate = lambda: 1 / 0
        with self.assertRaises(ZeroDivisionError):
            session.try_rows({0: torch.ones(4)}, {})
        self.assertTrue(torch.all(self.weight == 1))
        self.assertEqual(session.records[-1]["status"], "failed")

    def test_vocab_estimate(self):
        from wsm.comparison import token_update
        state = torch.tensor([2., 0.])
        delta, info = token_update(state, 2, margin=0)
        self.assertAlmostEqual(float(delta @ state), 2)
        self.assertAlmostEqual(info["strength"], 0.5)
        with self.assertRaises(ValueError):
            token_update(state, 2, control=state)

    def test_contrast_preserves_control(self):
        from wsm.comparison import token_update

        state = torch.tensor([1., 2.])
        control = torch.tensor([3., 0.])
        delta, _ = token_update(state, 3, control=control)
        self.assertAlmostEqual(float(delta @ state), 4)
        self.assertAlmostEqual(float(delta @ control), 0)

    def test_capture_and_patch(self):
        from wsm.comparison import ActivationCapture

        net = torch.nn.Sequential(torch.nn.Identity())
        batch = torch.tensor([[[1., 2.]], [[3., 4.]]])
        cap = ActivationCapture("full", 32, 2, 2, 1, 1)
        sites = {"test": net[0]}
        with cap.watch(net, sites):
            net(batch)
        original = cap.data[0, "test", 0]
        patch = ((0, "test", 0), 0, original[1])
        with cap.watch(net, sites, patch=patch):
            changed = net(batch)
        self.assertTrue(torch.equal(changed[0], batch[1]))
        self.assertTrue(torch.equal(net(batch), batch))
        with self.assertRaisesRegex(ValueError, "never reached"):
            with cap.watch(net, sites, patch=patch):
                pass
        self.assertFalse(net[0]._forward_hooks)
        self.assertFalse(net._forward_pre_hooks)

    def test_capture_exception(self):
        from wsm.comparison import ActivationCapture

        net = torch.nn.Sequential(torch.nn.Identity())
        cap = ActivationCapture("full", 8, 1, 2, 1, 1)
        with self.assertRaisesRegex(ValueError, "exceeded"):
            with cap.watch(net, {"block": net[0]}):
                net(torch.ones(1, 1, 2))
                net(torch.ones(1, 1, 2))
        self.assertFalse(net[0]._forward_hooks)
        self.assertFalse(net._forward_pre_hooks)

    def test_reload_preference(self):
        from test_editing import write_tiny_model
        from wsm.comparison import ActivationCapture, token_update

        parent = WeightModel.load(write_tiny_model(self.path / "base"))
        model = parent.model
        inputs = torch.tensor([[1]])
        capture = ActivationCapture("full", 1024, 1, 16, 1, 1)
        with torch.no_grad(), capture.watch(model, {"head": model.lm_head}):
            logits = model(inputs).logits[0, -1]
        original = int(logits.argmax())
        wanted = 2 if original != 2 else 3
        gap = float(logits.max() - logits[wanted])
        delta, info = token_update(capture.data[0, "head", 0][0], gap)

        def predict(handle):
            with torch.no_grad():
                return int(handle.model(inputs).logits[0, -1].argmax())

        def evaluate():
            return {"hit": int(predict(parent) == wanted)}

        session = EditSession(parent, evaluate, [Region("lm_head.weight", 0, 1)],
                              identity="fixture", history=self.path, target="hit", attempts=1)
        session.allow_output("lm_head.weight")
        trial = session.try_rows({wanted: delta}, info)
        self.assertEqual(trial["delta"], 1)
        self.assertEqual(predict(parent), original)

        selected = WeightModel.load(self.path / "base")
        selected.weights["lm_head.weight"][wanted].add_(delta)
        selected.save(self.path / "edited")
        restored = WeightModel.load(self.path / "edited")
        self.assertEqual(predict(restored), wanted)
        self.assertEqual(parent.tokenizer.get_vocab(), restored.tokenizer.get_vocab())


class RecoveryTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.model = WeightModel(torch.nn.Linear(4, 8, bias=False), None)
        self.weight = self.model.weights["weight"]
        self.weight.fill_(1)

    def open(self, **options):
        session = EditSession(self.model, lambda: {"value": float(self.weight.sum())},
                              [Region("weight", 0, 2)], identity="fixture", history=self.root,
                              attempts=5, target="value", **options)
        session.allow_output("weight")
        return session

    def test_branch_reopen_and_corruption(self):
        s = self.open()
        parent = s.try_edit(s.inspect()[0].id, scale=1.01)
        s.use(parent["id"])
        s.checkpoint("meal")
        child = s.try_rows({0: torch.ones(4)}, {})
        self.assertEqual(child["parent"], parent["id"])
        self.assertEqual(float(self.weight[0, 0]), float(torch.tensor(1.01)))
        s.use("original")

        other = self.open()
        other.use(child["id"])
        self.assertTrue(torch.all(self.weight[0] == 2.01))
        other.use("meal")
        saved = self.weight.clone()

        for path in (self.root / "rows").glob("*"):
            path.write_bytes(b"corrupt")
        with self.assertRaises(ValueError):
            other.use(child["id"])
        self.assertTrue(torch.equal(self.weight, saved))
        other.use("original")
        self.assertTrue(torch.all(self.weight == 1))

    def test_no_space_or_legacy(self):
        s = self.open(storage_bytes=1)
        row = s.try_rows({0: torch.ones(4)}, {})
        self.assertIn("shortfall", row["recovery_error"])
        with self.assertRaisesRegex(ValueError, "recovery"):
            s.use(row["id"])
        self.assertTrue(torch.all(self.weight == 1))

    def test_checkpoints_and_deduplication(self):
        session = self.open(checkpoint_every=2)
        update = {0: torch.ones(4)}
        first = session.try_rows(update, {})
        used = session.storage()["used"]
        self.assertFalse(first.get("checkpoint"))
        second = session.try_rows(update, {})
        self.assertEqual(second["checkpoint"], "interval")
        self.assertEqual(used, self.weight[0].element_size() * self.weight[0].numel())
        self.assertEqual(session.storage()["used"], 2 * used)
        session.try_rows(update, {})
        self.assertEqual(session.storage()["used"], 2 * used)
        self.assertEqual(first["result_id"], second["result_id"])

        adaptive = self.open(checkpoint_ms=0)
        row = adaptive.try_rows(update, {})
        self.assertEqual(row["checkpoint"], "adaptive")
        adaptive.use(row["id"])
        adaptive.checkpoint("saved")
        with self.assertRaises(FileExistsError):
            adaptive.checkpoint("saved")
        self.assertEqual(adaptive.remaining, 4)
        adaptive.use("original")

    def test_legacy_and_mismatched_original(self):
        session = self.open()
        trial = session.try_rows({3: torch.ones(4)}, {})
        self.weight[3].zero_()
        with self.assertRaisesRegex(ValueError, "mismatch"):
            session.use(trial["id"])
        self.assertTrue(torch.all(self.weight[3] == 0))
        del trial["patch"]
        with self.assertRaisesRegex(ValueError, "recovery"):
            session.use(trial["id"])
        self.assertEqual(session.history()[0]["status"], "completed")

    def test_verified_fallbacks(self):
        session = self.open(checkpoint_every=1)
        trial = session.try_rows({1: torch.ones(4)}, {})
        snapshot, = session.store.glob("snapshot-*")
        data = snapshot.read_bytes()
        snapshot.write_bytes(b"incomplete")
        session.use(trial["id"])
        self.assertTrue(torch.all(self.weight[1] == 2))
        session.use("original")

        snapshot.write_bytes(data)
        (session.store / trial["patch"][0]["digest"]).unlink()
        self.open().use(trial["id"])
        self.assertTrue(torch.all(self.weight[1] == 2))

    def test_snapshot_shortfall(self):
        session = self.open(checkpoint_every=1, storage_bytes=16)
        trial = session.try_rows({4: torch.ones(4)}, {})
        self.assertIn("shortfall", trial["checkpoint_error"])
        self.assertNotIn("checkpoint", trial)
        session.use(trial["id"])
        self.assertTrue(torch.all(self.weight[4] == 2))
        self.assertEqual(session.storage()["used"], 16)

    def test_refine_after_switch(self):
        session = self.open()
        result = session.probe(session.inspect()[0].id)
        session.use(result.attempts[0]["id"])
        with self.assertRaises(ValueError):
            session.refine(result, max_attempts=1)
        self.assertEqual(session.remaining, 3)

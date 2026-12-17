from contextlib import chdir
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import wsm


class OpeningTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(chdir(self.root))
        self.base = self.root / "model"
        self.base.mkdir()
        (self.base / "config.json").write_text(json.dumps({"model_type": "inkling2_loop"}))

    def test_discovery(self):
        model = wsm.open(self.base)
        self.assertEqual(model.settings.adapter, "inkling")
        self.assertIsNone(model.settings.judge)
        self.assertEqual(model.history(), [])
        self.assertEqual(model.prefer("monggo", over="mangga", dry_run=True)["attempts"], 0)
        self.assertFalse(model.settings.history.exists())

    def test_precedence(self):
        Path("wsm.toml").write_text('model = "model"\nattempts = 4\nhistory = "old"')
        model = wsm.open(history="new")
        self.assertEqual(model.settings.history, self.root / "new")
        self.assertEqual(model.settings.attempts, 4)
        with self.assertRaisesRegex(ValueError, "judge"):
            wsm.open(judge="missing")

    def test_cli(self):
        from wsm.cli import main
        with patch("wsm.session_tui.run") as run:
            self.assertEqual(main(["open", "model"]), 0)
            run.assert_called_once()

    def test_ambiguity(self):
        local = self.root / "judge"
        other = self.root / "elsewhere" / "judge"
        for path in (local, other):
            path.mkdir(parents=True)
            (path / "config.json").write_text('{"model_type":"qwen3","hidden_size":2560}')
        with chdir(other.parent):
            with self.assertRaisesRegex(ValueError, "Multiple local judges"):
                wsm.open(self.base)
            self.assertEqual(wsm.open(self.base, judge=local).settings.judge, local)

    def test_preview(self):
        model = wsm.open(self.base)
        plan = model.vocab.prefer("mbah", over="simbah", dry_run=True)
        self.assertEqual(plan["targets"], "R8")
        self.assertEqual(plan["controls"], "R7")
        with self.assertRaisesRegex(ValueError, "No clear pair"):
            model.prefer("unknown", over="other", dry_run=True)
        self.assertFalse(model.settings.history.exists())

    def test_feedback(self):
        model = wsm.open(self.base)
        path = model.settings.history / "saved"
        path.mkdir(parents=True)
        (path / "session.json").write_text("{}")
        row = dict(id="saved/1", details=dict(replies=["one", "two"]), allowed=False)
        (path / "start-1.json").write_text(json.dumps(row))
        with self.assertRaisesRegex(ValueError, "reply"):
            model.review("saved/1", expected="corrected")
        model.review("saved/1", passed=True)
        model.review("saved/1", "Check register")
        model.review("saved/1", expected="corrected", reply="R2")
        saved, = wsm.open(self.base).history()
        self.assertFalse(saved["allowed"])
        self.assertEqual(saved["details"], row["details"])
        self.assertEqual(len(saved["reviews"]), 3)

    def legacy_fixture(self):
        import hashlib
        from wsm.history import fingerprint

        judge = self.root / "judge"
        judge.mkdir()
        (judge / "config.json").write_text('{"model_type":"qwen3","hidden_size":2560}')
        cases = self.root / "cases"
        cases.write_bytes(b"prompts")
        args = wsm.open(self.base).settings
        source = args.history / "legacy-source"
        source.mkdir(parents=True)
        (source / "inkling_test.py").write_bytes(b"original")

        snapshots = (fingerprint(self.base) + fingerprint(judge)).encode()
        old = hashlib.sha256(snapshots + b"promptsoriginal").hexdigest()
        saved = args.history / "saved"
        saved.mkdir()
        (saved / "session.json").write_text(json.dumps(dict(identity=old)))
        digest = hashlib.sha256(b"original").hexdigest()
        self.enterContext(patch("wsm.history.LEGACY", {"test": digest}))
        return args, cases, old

    def test_migration(self):
        from wsm.history import identities

        args, cases, old = self.legacy_fixture()
        current, previous = identities(args, cases)
        self.assertEqual(previous, old)
        self.assertNotEqual(current, old)
        self.assertEqual(identities(args, cases), (current, previous))
        cases.write_bytes(b"different")
        with self.assertRaisesRegex(ValueError, "do not match"):
            identities(args, cases)

    def test_invalid_link(self):
        from wsm.history import identities

        args, cases, old = self.legacy_fixture()
        current, _ = identities(args, cases)
        link = args.history / f"migration-{current}.json"
        link.write_text(json.dumps(dict(legacy=old, identity="different")))
        with self.assertRaisesRegex(ValueError, "Invalid legacy"):
            identities(args, cases)

    def test_packaged_examples(self):
        from wsm.edits.scope import DICTIONARY

        benchmark = Path(__file__).resolve().parents[3] / "examples/benchmark"
        for name in ("javanese-spelling.tsv", "javanese-vocab.tsv", "javanese-public.json"):
            self.assertEqual((benchmark / name).read_bytes(), DICTIONARY.with_name(name).read_bytes())

    def test_shell_without_inference(self):
        from wsm.cli import main
        commands = ["inspect", "prefer mbah over simbah --dry-run", "history", "quit"]
        with patch("builtins.input", side_effect=commands), patch("builtins.print") as output:
            self.assertEqual(main(["open", "model"]), 0)
            output.assert_any_call("targets", "R8")
        self.assertFalse(Path(".wsm").exists())

    def test_trial_limits(self):
        import sys
        from types import SimpleNamespace
        from unittest.mock import Mock

        model = wsm.open(self.base, attempts=2)
        model.session = session = Mock(remaining=2)
        session.stop_reason.side_effect = lambda: None if session.remaining else "budget"
        model.loaded = (None, None, SimpleNamespace(remaining=6, base=Mock(judge=None)))
        factors = []

        def measure(session, tracer, factor):
            factors.append(factor)
            session.remaining -= 1
            tracer.remaining -= 2
            scores = [dict(generated=True)]
            result = dict(passed=False, scores=scores)
            return dict(id=str(len(factors)), details=dict(spelling=result))

        modules = {
            "wsm.edits.spelling": SimpleNamespace(spell=measure),
            "wsm.edits.vocabulary": SimpleNamespace(Vocabulary=None, success=None),
        }
        with patch.dict(sys.modules, modules):
            result = model.prefer("monggo", over="mangga", attempts=5)
            self.assertEqual(result["ids"], ["1", "2"])
            self.assertEqual(result["reason"], "budget")
            self.assertLess(factors[1], factors[0])
            self.assertEqual(model.vocab.prefer("monggo", over="mangga")["attempts"], 0)
            session.remaining = 2
            self.assertEqual(model.prefer("monggo", over="mangga")["ids"], ["3"])

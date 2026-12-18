"""Local checks for tracing and vocabulary experiments."""
import unittest

import torch

from wsm.inspection.tracing import Capture, occurrence, replay_check


class TraceTests(unittest.TestCase):
    def test_modes(self):
        model = torch.nn.Sequential(torch.nn.Identity())
        x = torch.tensor([[[1., 2.]]])
        for mode in ("auto", "full", "replay"):
            capture = Capture(mode, 1000, 1, 2, 1, 2)
            with capture.watch(model, {"test": model[0]}):
                model(x)
            self.assertFalse(model[0]._forward_hooks)
            if mode == "full":
                self.assertTrue(torch.equal(capture.data[0, "test", 0], x[:, -1]))
            if mode == "auto":
                self.assertAlmostEqual(capture.data[0, "test", 0].item(), 5**0.5, places=5)
            if mode == "replay":
                self.assertFalse(capture.data)
        self.assertEqual(Capture("auto", 0, 1, 2, 1, 2).mode, "replay")
        with self.assertRaises(ValueError):
            Capture("full", 0, 1, 2, 1, 2)

    def test_replay_context(self):
        with self.assertRaises(ValueError):
            replay_check("a", "b", [[1]], [[1]])
        with self.assertRaises(ValueError):
            replay_check("a", "a", [[1]], [[2]])
        with self.assertRaisesRegex(ValueError, "0, 4"):
            occurrence("aku aku", "aku", None)
        self.assertEqual(occurrence("aku aku", "aku", 2), 4)


class MappingTests(unittest.TestCase):
    def test_pair_evidence(self):
        from wsm.edits.vocabulary import discover, resolve

        cases = [{} for _ in range(6)] + [{"target": "Aku wis mangan."}, {"target": "Kula sampun nedha."}]
        cases[4:6] = [{"target": "Aku wis tekan omah."}, {"target": "Kula sampun dumugi ing griya."}]
        proposals = discover(cases)
        self.assertEqual(proposals["mangan", "nedha"], [(6, 7)])
        self.assertEqual(resolve("mangan", "nedha", "auto", proposals), ([7], [6]))
        with self.assertRaises(ValueError):
            resolve("mangan", "dhahar", "auto", proposals)
        with self.assertRaises(ValueError):
            resolve("aku", "kula", "R8/R8", proposals)

    def test_word_boundaries(self):
        from wsm.edits.vocabulary import replace_word

        self.assertEqual(replace_word("Akuku, aku wis.", "aku", "kula"), ("Akuku,", " aku", " kula"))
        self.assertIsNone(replace_word("Akuku", "aku", "kula"))

    def test_rule_conflicts(self):
        from wsm.edits.vocabulary import mappings

        rules = [("aku", "kulo", "R8/R7", "dictionary"), ("aku", "kula", "R8/R7", "agent")]
        with self.assertRaisesRegex(ValueError, "conflicting"):
            mappings(rules, {})

    def test_spelling_and_controls(self):
        from wsm.edits.vocabulary import resolve, rewrite_prefix, mappings

        source = {("aku", "kula"): [(4, 5), (6, 7)]}
        self.assertEqual(resolve("kula", "kulo", "auto", source), ([5, 7], [4, 6]))
        changes = mappings([("aku", "kulo", "auto", "command")], source)
        self.assertEqual(rewrite_prefix("Simbah, aku", changes, 7), "Simbah, kulo")
        self.assertEqual(rewrite_prefix("Aku lan kanca", changes, 6), "Aku lan kanca")

    def test_review_and_repetition(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from wsm.edits.vocabulary import main_reply, read_review, success

        details = {
            "words": [dict(case=1, generated=True)],
            "regressions": [],
            "grades": [dict(meaning=True, natural=True)],
            "replies": ["sampun sampun sampun"],
            "truncated": [False],
        }

        row = dict(id="demo/3", details=details)
        self.assertFalse(success(row))
        self.assertEqual(main_reply("Aku wis mangan.\nNote: kulo"), "Aku wis mangan.")
        details["replies"] = ["Kulo sampun nedha."]
        details["truncated"] = [True]
        self.assertFalse(success(row))
        details["truncated"] = [False]
        with TemporaryDirectory() as root:
            path = Path(root) / "review.tsv"
            path.write_text("demo/2\treviewer\tpass\tCorrect")
            with self.assertRaises(ValueError):
                read_review(path, row)
            path.write_text("demo/3\treviewer\tpass\tCorrect")
            self.assertEqual(read_review(path, row)["verdict"], "pass")

    def test_plateau(self):
        from wsm.edits.vocabulary import stalled

        rows = [dict(rows=[2, 3], evidence=dict(factor=i), details=dict(words=[dict(generated=False)]))
                for i in range(1, 5)]
        self.assertTrue(stalled(rows))
        self.assertFalse(stalled(rows[:-1]))
        rows[-1]["details"]["words"][0]["generated"] = True
        self.assertFalse(stalled(rows))

    def test_dictionary(self):
        from pathlib import Path
        from wsm.edits.vocabulary import mappings, read_dictionary, rewrite_prefix

        path = Path(__file__).resolve().parents[1] / "benchmark/javanese-vocab.tsv"
        entries = mappings(read_dictionary(path), {})
        self.assertEqual([e.new for e in entries], ["mbah", "kulo", "sampun", "nedha"])
        self.assertEqual(entries[0].controls, [6])
        actual = rewrite_prefix("Simbah, aku wis mangan.", entries, 7)
        self.assertEqual(actual, "Mbah, kulo sampun nedha.")
        self.assertEqual(rewrite_prefix("Aku wis mangan.", entries, 6), "Aku wis mangan.")

    def test_control_basis(self):
        from wsm.edits.vocabulary import projection
        from wsm.comparison import token_update

        state = torch.tensor([1., 2., 3.])
        control = torch.tensor([0., 1., 0.])
        basis = torch.tensor([[1.], [0.], [0.]])
        vector = projection(state, control, basis)
        delta, _ = token_update(state, gap=2, control=vector)
        self.assertAlmostEqual(float(delta @ state), 3)
        self.assertAlmostEqual(float(delta @ control), 0)
        self.assertAlmostEqual(float(delta @ basis[:, 0]), 0)


class DiagnosisTests(unittest.TestCase):
    def test_aligned_donor(self):
        import json
        from types import SimpleNamespace
        from unittest.mock import patch
        from wsm.inspection.tracing import Tracer
        from wsm.workspace import Workspace

        class Fixture(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.layer = torch.nn.Identity()
                self.lm_head = torch.nn.Linear(2, 2, bias=False)
                self.logit_softcap = torch.nn.Identity()
                self.generation_config = SimpleNamespace(to_json_string=lambda: "{}")

            def forward(self, states):
                return self.lm_head(self.layer(states))

        model = Fixture()
        with torch.no_grad():
            model.lm_head.weight.copy_(torch.eye(2))
        handle = SimpleNamespace(model=model, device=torch.device("cpu"))
        batch = torch.zeros(8, 1, 2)
        batch[:, 0, 0] = 1
        explicit = batch.clone()
        explicit[7, 0] = torch.tensor([0., 1.])
        modules = {"test": model.layer, "head": model.lm_head}
        cases = [dict(prompt="test") for _ in range(8)]

        def generate(x):
            return model(x).argmax(-1).tolist()

        def assess(tokens):
            return dict(tokens=tokens, replies=["reply"] * 8,
                        grades=[dict(register=t == [1], meaning=True, natural=True) for t in tokens])

        log = []
        def ordinary():
            log.append(generate(batch))
            return log[-1]

        base = SimpleNamespace(
            model=handle, cases=cases, judge=None, stop=9,
            inputs={"ids": batch}, generate=ordinary, assess=assess,
        )
        donor = SimpleNamespace(
            model=handle, cases=cases, generate=lambda: generate(explicit), assess=assess,
        )
        cap = Capture("full", 4096, 8, 2, 2, 1)
        with cap.watch(model, modules):
            initial = ordinary()
        with (
            patch("wsm.inspection.tracing.sites", return_value=modules),
            patch("wsm.inspection.tracing.Comparison", return_value=donor),
        ):
            tracer = Tracer(base, initial, "test", cap, 8192, 3)
            workspace = Workspace(None)
            workspace.loaded = (base, initial, tracer, {}, None)
            workspace.session = SimpleNamespace(state={}, baseline=dict(details=assess(initial)))
            report = workspace.trace("krama")
            self.assertEqual(json.loads(json.dumps(report, allow_nan=False)), report)
            self.assertEqual(report["controls"], ["R5", "R7"])
            self.assertFalse(report["ordinary"]["R8"]["register"])
            self.assertTrue(report["explicit"]["R8"]["register"])
            self.assertEqual(report["associations"]["R8"]["site"], "test")
            self.assertIsNone(report["skipped"])
            self.assertEqual(report["transfer"]["reply_id"], "R8")
            self.assertTrue(report["transfer"]["results"]["R8"]["register"])
            self.assertTrue(report["transfer"]["restored"])
            self.assertEqual(report["remaining"], 0)

            limited = Tracer(base, initial, "test", cap, 8192, 1)
            skipped = limited.diagnose(assess(initial))
            self.assertIsNone(skipped["transfer"])
            self.assertIn("two trace passes", skipped["skipped"])
            self.assertEqual(skipped["remaining"], 0)

            replay = Capture("replay", 0, 8, 2, 2, 1)
            last_pass = Tracer(base, initial, "test", replay, 8192, 1)
            comparison = last_pass.diagnose(assess(initial))
            self.assertTrue(comparison["explicit"]["R8"]["register"])
            self.assertIsNone(comparison["source"])
            self.assertEqual(comparison["associations"], {})
            self.assertIsNone(comparison["transfer"])
            self.assertIn("baseline replay", comparison["skipped"])
            self.assertEqual(comparison["remaining"], 0)

            def no_judge(tokens):
                return dict(tokens=tokens, replies=["reply"] * 8, grades=[
                    dict(meaning=None, register=None, natural=None) for _ in tokens
                ])

            ungraded = Tracer(base, initial, "test", cap, 8192, 3)
            donor.assess = no_judge
            report = ungraded.diagnose(no_judge(initial))
            self.assertIsNone(report["explicit"]["R8"]["register"])
            self.assertIsNone(report["transfer"])
            self.assertIn("No judge", report["skipped"])
            self.assertEqual(report["remaining"], 2)
        self.assertEqual(tracer.remaining, 0)
        self.assertEqual(log[1][7], [1])
        self.assertEqual(log[1][:7], initial[:7])
        self.assertEqual(log[2], initial)
        self.assertFalse(model.layer._forward_hooks)


class ShellTests(unittest.TestCase):
    def test_discovery_read_only(self):
        from contextlib import redirect_stdout
        from io import StringIO
        import json
        from types import SimpleNamespace
        from wsm.edits.vocabulary import Vocabulary, DICTIONARY

        path = DICTIONARY.with_name("javanese-public.json")
        comp = SimpleNamespace(cases=json.loads(path.read_text()))
        details = {"grades": [{"reasons": ["wrong register"]}] * 8}
        session = SimpleNamespace(baseline={"details": details}, remaining=2)
        vocab = Vocabulary(session, comp)
        stream = StringIO()

        with redirect_stdout(stream):
            vocab.command(["discover", "krama"])
            vocab.command(["suggest", "aku", "kulo", "R8"])
            vocab.command(["prefer", "Mbah", "over", "Simbah"])

        output = stream.getvalue()

        self.assertIn("Agent inference", output)
        self.assertIn("Dictionary preference", output)
        self.assertIn("aku → kula public pairs 2", output)
        self.assertEqual(vocab.entries[0].targets, [7])
        self.assertEqual(vocab.entries[0].controls, [6])
        self.assertEqual(session.remaining, 2)


class SpellingTests(unittest.TestCase):
    def test_invitation_and_fruit(self):
        from wsm.edits.spelling import read_pairs, check_spelling, SPELLING
        old, new, targets, controls = read_pairs(SPELLING)
        self.assertEqual((old, new), ("mangga", "monggo"))
        self.assertEqual(len(targets), len(controls))
        before = ["Mangga, Pak.", "Mangga"]
        self.assertTrue(check_spelling(before, ["Monggo, Pak.", "Mangga"], old, new))
        self.assertFalse(check_spelling(before, ["Monggo, Pak.", "Monggo"], old, new))
        self.assertFalse(check_spelling(before, ["Mangga, Pak.", "Mangga"], old, new))
        self.assertFalse(check_spelling(before, ["Monggo.", "Mangga"], old, new))

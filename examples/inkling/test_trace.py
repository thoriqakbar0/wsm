"""Exercise the public reply trace on a small, deterministic CPU model."""
from contextlib import redirect_stdout
from copy import copy
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch

import wsm
from wsm.inspection.tracing import Capture, Tracer
from wsm.session_tui import Shell


class Fixture(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.layer = torch.nn.Identity()
        self.lm_head = torch.nn.Linear(2, 2, bias=False)
        with torch.no_grad():
            self.lm_head.weight.copy_(torch.eye(2))
        self.logit_softcap = torch.nn.Identity()
        self.generation_config = SimpleNamespace(to_json_string=lambda: "{}")

    def forward(self, states):
        return self.lm_head(self.layer(self.layer(states)))


class TraceTests(unittest.TestCase):
    def workspace(self, mode="auto", passes=1):
        root = Path(self.enterContext(TemporaryDirectory()))
        (root / "config.json").write_text('{"model_type":"inkling2_loop"}')
        model = wsm.open(root, history=root / "history", capture=mode, trace_passes=passes)
        network = Fixture()
        modules = {"L8": network.layer, "head": network.lm_head}
        tokenizer = SimpleNamespace(
            decode=lambda ids, **kw: "".join("ab"[i] for i in ids),
            encode=lambda text, **kw: ["ab".index(c) for c in text],
        )
        handle = SimpleNamespace(model=network, tokenizer=tokenizer, device=torch.device("cpu"))
        self.states = torch.tensor([[[2., 0.]], [[0., 3.]], [[4., 0.]]])

        def generate():
            return [[network(x.unsqueeze(0)).argmax().item() for x in self.states]]

        batch = SimpleNamespace(model=handle, judge=None, cases=[dict(prompt="Repeat")], stop=9,
                                inputs={"ids": torch.tensor([1])}, generate=generate)
        capture = Capture(mode, 4096, 1, 2, 3, 3)
        with capture.watch(network, modules):
            tokens = generate()
        with patch("wsm.inspection.tracing.sites", return_value=modules):
            tracer = Tracer(batch, tokens, "test", capture, 16384, passes)
        model.loaded = (batch, tokens, tracer, {}, None)
        return model

    def test_reply_and_token_contrast(self):
        sites = [
            dict(site="L8", visit=1, norm=4.),
            dict(site="L8", visit=2, norm=4.),
            dict(site="head", visit=1, norm=4.),
        ]
        expected = dict(
            reply_id="R1", prompt="Repeat", reply="aba",
            prefix="ab", step=2, fragment="a", occurrence=2, prefer="b",
            token=0, token_text="a", alternative_token=1, alternative_text="b",
            score_difference=-4., sites=sites,
        )

        modes = [("auto", "replay", 0), ("full", "capture", 1), ("replay", "replay", 0)]
        for mode, source, remaining in modes:
            with self.subTest(mode=mode), self.workspace(mode) as model:
                self.assertEqual(model.replies(), {"R1": "aba"})
                result = model.trace("R1", "a", prefer="b", index=2)
                self.assertEqual(json.loads(json.dumps(result, allow_nan=False)), result)
                self.assertEqual(result, dict(expected, source=source, remaining=remaining))
                self.assertFalse(model.settings.history.exists())

    def test_trace_budget(self):
        with self.workspace(passes=0) as model:
            result = model.trace("R1")
            self.assertEqual(result["source"], "summary")
            self.assertEqual(result["sites"][0]["norm"], 2.)
            self.assertIsNone(result["score_difference"])
            self.assertIsNone(result["alternative_text"])
            for args in [("R2",), ("R1", "a"), ("R1", "missing")]:
                with self.assertRaises(ValueError):
                    model.trace(*args)
            with self.assertRaisesRegex(ValueError, "fragment"):
                model.trace("R1", prefer="b")
            with self.assertRaisesRegex(ValueError, "nonempty alternative"):
                model.trace("R1", "b", prefer="")
            with self.assertRaisesRegex(ValueError, "reply ID"):
                model.trace("krama", "b")
            with self.assertRaisesRegex(ValueError, "trace passes"):
                model.trace("R1", "b")

    def test_replay_mismatch(self):
        with self.workspace() as model:
            self.states[0, 0] = torch.tensor([0., 2.])
            with self.assertRaisesRegex(ValueError, "Unverified replay"):
                model.trace("R1", "b")
            self.assertEqual(model.trace("R1")["remaining"], 0)

    def test_custom_replies(self):
        with self.workspace("full", passes=2) as model:
            custom = copy(model.tracer.base)
            custom.cases = [dict(prompt="New")]
            with patch("wsm.inspection.tracing.Comparison", return_value=custom):
                self.assertEqual(model.generate("New"), "aba")
                self.assertEqual(model.trace("R2")["prompt"], "New")
                model.session = Mock(state={"edited": True})
                self.assertEqual(model.generate("New"), "aba")
                with self.assertRaisesRegex(ValueError, "original"):
                    model.trace("R1")
                model.session.state = {}
            self.assertEqual(model.replies(), {"R1": "aba", "R2": "aba"})
            self.assertEqual(model.trace("R2")["remaining"], 0)

    def test_shell_formats_the_same_evidence(self):
        with self.workspace() as model, redirect_stdout(StringIO()) as stream:
            shell = Shell(model)
            shell.dispatch(["replies"])
            shell.dispatch("trace R1 a --prefer b --occurrence 2".split())
        output = stream.getvalue()
        for text in ("R1 aba", "R1 step 2", "Verified token replay", "pass 2",
                     "score difference -4.0", "First aligned token only", "0 generation passes"):
            self.assertIn(text, output)

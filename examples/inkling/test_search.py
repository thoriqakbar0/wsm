"""Offline contracts for the bounded Inkling comparison."""

import unittest

from examples.inkling.search import edit_scope, fixed_sweep, parse_edit
from wsm.adapters.judge import score


class InklingSearchTests(unittest.TestCase):
    def test_fixed_scope(self):
        scope = edit_scope()
        sweep = fixed_sweep()
        self.assertGreater(len(scope), 50)
        self.assertEqual(len(set(sweep)), 50)
        for candidate in sweep:
            self.assertIn(candidate, scope)
            name, start, scale = parse_edit(candidate)
            self.assertIn("o_proj.linear.weight", name)
            self.assertTrue(0 <= start <= 2296)
            self.assertTrue(0.95 <= scale <= 1.05)

    def test_rejects_extra_actions(self):
        for bad in ("train", "scale 1 2 nan", fixed_sweep()[0] + " change judge"):
            with self.assertRaises(ValueError):
                parse_edit(bad)

    def test_pair_requires_both(self):
        grades = [dict(meaning=True, natural=True, register=None) for _ in range(8)]
        for grade in grades[3:]:
            grade["register"] = True
        self.assertEqual(score(grades)["score"], 1.0)
        grades[7]["register"] = False
        result = score(grades)
        self.assertEqual(result["pairs"], [True, False])
        self.assertLess(result["score"], 1.0)
        self.assertEqual(result["ambiguous"], 3)


class LocalOptimizerTests(unittest.TestCase):
    def test_paired_budget(self):
        from types import SimpleNamespace
        from unittest.mock import Mock
        from examples.inkling.search import Search

        judge = Mock()
        judge.choose.return_value = [1]
        search = Search(SimpleNamespace(judge=judge), None, 500, {"score": 0.2}, 50)
        search.attempt = Mock(return_value={"score": 0.4, "pairs": [True, False],
                                           "grades": [{"reasons": ["too casual"]}]})
        search.run()
        self.assertEqual(len(search.completed), 50)
        self.assertEqual(judge.choose.call_count, 49)
        self.assertIn("too casual", judge.choose.call_args.args[0][0])
        calls = [c.args for c in search.attempt.call_args_list]
        self.assertEqual(calls[::2], [("fixed", text) for text in fixed_sweep()])
        self.assertEqual(calls[1::2], [("gepa", text) for text in search.completed])

    def test_rolls_back_failure(self):
        from types import SimpleNamespace
        import torch
        from examples.inkling.search import temporary_edit

        text = fixed_sweep()[0]
        name, _, _ = parse_edit(text)
        weight = torch.ones(2304, 3072, dtype=torch.bfloat16)
        handle = SimpleNamespace(weights={name: weight})
        with self.assertRaisesRegex(RuntimeError, "interrupted"):
            with temporary_edit(handle, text) as changed:
                self.assertEqual(changed, 8 * 3072)
                self.assertTrue((weight[8:] == 1).all())
                raise RuntimeError("interrupted")
        self.assertTrue((weight == 1).all())

"""Exercise the same live WSM edit and rollback used by the local GPU probe."""

from importlib.util import find_spec
import tempfile
import unittest
from pathlib import Path

if find_spec("torch") is None:
    raise unittest.SkipTest("Inkling probes need PyTorch")

import torch

from examples.inkling.probe import compare, prompts
from wsm.editing import WeightModel


class ProbeTests(unittest.TestCase):
    def setUp(self):
        self.model = WeightModel(torch.nn.Linear(16, 12, bias=False, dtype=torch.bfloat16), None)
        self.original = self.model.weights["weight"].clone()
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name)

    def test_live_edit(self):
        seen = []

        def generate():
            weight = self.model.weights["weight"]
            seen.append(weight.clone())
            return [[2, 3]], weight[0:1].float().clone()

        result = compare(self.model, "weight", generate, self.path)
        self.assertEqual(len(seen), 3)
        self.assertTrue(torch.equal(seen[0], self.original))
        self.assertTrue(torch.equal(seen[1][:8], self.original[:8] * 1.01))
        self.assertTrue(torch.equal(seen[1][8:], self.original[8:]))
        self.assertTrue(torch.equal(seen[2], self.original))
        self.assertGreater(result["changed_weights"], 0)
        self.assertGreater(result["changed_logits"], 0)
        self.assertEqual(result["changed_replies"], 0)

    def test_rollback_on_error(self):
        def generate():
            if not torch.equal(self.original, self.model.weights["weight"]):
                raise RuntimeError("generation failed")
            return [[1]], torch.ones(1, 3)

        with self.assertRaisesRegex(RuntimeError, "generation failed"):
            compare(self.model, "weight", generate, self.path)
        self.assertTrue(torch.equal(self.original, self.model.weights["weight"]))
        self.assertTrue((self.path / "baseline.json").is_file())

    def test_invalid_comparisons(self):
        replies = iter([1, 2, 3])
        with self.assertRaisesRegex(RuntimeError, "replay"):
            compare(self.model, "weight", lambda: ([[next(replies)]], torch.ones(1, 2)), self.path)
        self.model.weights["weight"].zero_()
        with self.assertRaisesRegex(RuntimeError, "no effect"):
            compare(self.model, "weight", lambda: ([[1]], torch.ones(1, 2)), self.path / "zero")

    def test_logits_must_replay(self):
        scores = iter([1.0, 2.0, 3.0])
        with self.assertRaisesRegex(RuntimeError, "replay"):
            compare(self.model, "weight", lambda: ([[1]], torch.tensor([next(scores)])), self.path)
        self.assertTrue(torch.equal(self.model.weights["weight"], self.original))

    def test_prompt_controls(self):
        cases = prompts()
        self.assertEqual(len(cases), 14)
        self.assertEqual([p["case"] for p in cases[8:]], [1, 2, 3, 4, 7, 8])
        self.assertTrue(all("target" not in p for p in cases))
        for control in cases[8:]:
            case = cases[control["case"] - 1]
            self.assertIn(case["prompt"], control["prompt"])
            self.assertNotEqual(control["group"], case["group"])


@unittest.skipUnless(torch.cuda.is_available(), "Packed projections require CUDA")
class ProjectionTests(unittest.TestCase):
    def setUp(self):
        self.routes = torch.tensor([[1, 0], [0, 1]], device="cuda")
        self.inputs = torch.arange(64, dtype=torch.bfloat16, device="cuda").view(2, 32)
        levels = torch.tensor([0., 0.5, 1., 1.5, 2., 3., 4., 6.], device="cuda")
        self.lookup = torch.cat([levels, -levels])

    def get_tensor(self, name):
        return self.tensors[name]

    def check_projection(self, reference):
        from wsm.adapters.packed import _Projection

        projection = _Projection(self, "w", 2, 2, 32).cuda()
        output = projection(self.inputs, self.routes, 2, self.lookup)
        expected = reference[self.routes] @ self.inputs[:, None, :, None].float()
        torch.testing.assert_close(output, expected.reshape(4, 2).bfloat16(), rtol=0, atol=0)

    def test_nvfp4_routes(self):
        # Four rows containing all 16 signed codes, in low-nibble-first order.
        codes = torch.arange(128).reshape(2, 2, 32) % 16
        packed = codes[..., ::2] + 16 * codes[..., 1::2]
        scales = torch.arange(1, 9).reshape(2, 2, 2).float()
        self.tensors = {
            "w": packed.byte(), "w_scale": scales.to(torch.float8_e4m3fn),
            "w_amax": torch.tensor([2., 4.]), "w_outer_scale_denominator": torch.tensor([2.]),
        }
        values = self.lookup[codes.cuda()] * scales.cuda().repeat_interleave(16, dim=-1)
        values[1] *= 2
        self.check_projection(values)

    def test_mxfp8_routes(self):
        data = torch.arange(128).reshape(2, 2, 32).float().to(torch.float8_e4m3fn)
        scales = torch.tensor([126, 127, 128, 129], dtype=torch.uint8).reshape(2, 2, 1)
        self.tensors = {"w": data, "w_scale": scales}
        self.check_projection((data.float() * torch.exp2(scales.float() - 127)).cuda())

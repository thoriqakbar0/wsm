"""End-to-end offline Theta latent editing, conditioning, and publication tests."""
from importlib.machinery import ModuleSpec
from importlib.util import module_from_spec
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_editing import _stack, write_tiny_model
from wsm import Theta, WeightModel, execute_program
from wsm.errors import WeightlessError

ROOT = Path(__file__).resolve().parents[1]
CASES = [{"prompt": "a b", "target": "c"}, {"prompt": "a", "target": "b"}]

LAZY_IMPORT_SCRIPT = """
import importlib.abc
import sys

blocked = ("torch", "transformers", "diffusers", "theta")

class Block(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        if any(fullname == prefix or fullname.startswith(prefix + ".") for prefix in blocked):
            raise ModuleNotFoundError(fullname)
        return None

sys.meta_path.insert(0, Block())
import wsm
from wsm import Theta, WeightModel, execute_program
assert Theta.__name__ == "Theta"
assert WeightModel.__name__ == "WeightModel"
assert callable(execute_program)
for prefix in blocked:
    assert prefix not in sys.modules, prefix
print("ok")
"""

EDIT_PROGRAM_TEMPLATE = """\
from wsm import Theta

def edit(model):
    theta = Theta.load({theta_dir!r}, device=str(model.device))
    encoded = theta.encode(model)
    encoded.latents[0].mul_(0.95)
    theta.decode(encoded, model)
"""


def _theta_stack():
    editing = _stack()
    if editing is None:
        return None
    try:
        import torch
        from safetensors.torch import load_file, save_file
        from theta import LAPEStore, ThetaConfig, ThetaModel, WeightSpacePipeline
        from theta.lape import LAPE_CONFIG, layer_string
        from theta.pipeline_weight_space import PIPELINE_CONFIG
    except ImportError:
        if os.environ.get("WSM_REQUIRE_THETA_TESTS") == "1":
            raise
        return None
    return {
        "torch": torch,
        "load_file": load_file,
        "save_file": save_file,
        "LAPEStore": LAPEStore,
        "ThetaConfig": ThetaConfig,
        "ThetaModel": ThetaModel,
        "WeightSpacePipeline": WeightSpacePipeline,
        "LAPE_CONFIG": LAPE_CONFIG,
        "layer_string": layer_string,
        "PIPELINE_CONFIG": PIPELINE_CONFIG,
    }


def write_tiny_theta(directory, model_for_lape=None):
    stack = _theta_stack()
    if stack is None:
        raise unittest.SkipTest("wsl-theta dependencies unavailable")

    torch = stack["torch"]
    torch.manual_seed(7)
    config = stack["ThetaConfig"](d_model=128, num_layers=1)
    theta_model = stack["ThetaModel"](config).eval()

    # Non-zero AdaLN heads so synthetic checkpoints exercise description conditioning.
    with torch.no_grad():
        for name, parameter in theta_model.named_parameters():
            if "adaln.linear.weight" in name:
                torch.nn.init.normal_(parameter, std=0.02)

    store = None
    if model_for_lape is not None:
        preprocessing = directory / "preprocessing"
        preprocessing.mkdir(parents=True, exist_ok=True)
        layer_keys = sorted({
            stack["layer_string"](name, tuple(tensor.shape))
            for name, tensor in model_for_lape.model.state_dict().items()
            if tensor.is_floating_point() and tensor.numel()
        })
        embeddings = torch.nn.functional.normalize(torch.randn(len(layer_keys), 512), dim=-1)
        (preprocessing / "lape_index.json").write_text(json.dumps(layer_keys) + "\n", encoding="utf-8")
        stack["save_file"]({"embeddings": embeddings}, preprocessing / "lape.safetensors")
        store = stack["LAPEStore"](preprocessing)

    pipeline = stack["WeightSpacePipeline"](
        model=theta_model,
        lape_config=stack["LAPE_CONFIG"],
        lape_store=store,
        **stack["PIPELINE_CONFIG"],
    )
    pipeline.save_pretrained(directory)
    return directory


class ThetaImportTests(unittest.TestCase):
    def test_missing_theta_package(self):
        packages = ("torch", "transformers", "safetensors", "diffusers", "huggingface_hub", "theta")
        available = {name: module_from_spec(ModuleSpec(name, loader=None)) for name in packages}

        for package in packages:
            modules = {**available, package: None}
            with self.subTest(package=package), patch.dict(sys.modules, modules):
                with self.assertRaises(WeightlessError) as caught:
                    Theta.load(ROOT)

                self.assertEqual(caught.exception.code, "unsupported_target")
                self.assertIn(package, str(caught.exception))
                self.assertIn("pip install 'wsm[theta]'", str(caught.exception))

    def test_lazy_import(self):
        env = os.environ.copy()
        env["PYTHONPATH"] = str(ROOT / "src")
        completed = subprocess.run(
            [sys.executable, "-c", LAZY_IMPORT_SCRIPT],
            env=env,
            capture_output=True,
            text=True,
        )
        self.assertEqual(completed.returncode, 0, completed.stdout + completed.stderr)
        self.assertIn("ok", completed.stdout)


class ThetaTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.stack = _theta_stack()
        if cls.stack is None:
            raise unittest.SkipTest("wsl-theta dependencies unavailable")
        cls.tmp = tempfile.TemporaryDirectory(prefix="wsm-theta-test-")
        cls.root = Path(cls.tmp.name)
        cls.model_dir = write_tiny_model(cls.root / "lm-source")
        template_model = WeightModel.load(cls.model_dir)
        cls.theta_dir = write_tiny_theta(cls.root / "theta-source", model_for_lape=template_model)
        cls.theta_no_lape_dir = write_tiny_theta(cls.root / "theta-no-lape", model_for_lape=None)
        cls.theta = Theta.load(cls.theta_dir, device="cpu")

    @classmethod
    def tearDownClass(cls):
        if hasattr(cls, "tmp"):
            cls.tmp.cleanup()

    def test_offline_load_and_devices(self):
        torch = self.stack["torch"]

        indexed = Theta.load(self.theta_dir, device="cpu:0")
        self.assertEqual(indexed.device, torch.device("cpu"))
        self.assertIsNotNone(indexed.source_snapshot_sha256)
        self.assertTrue(indexed.source_snapshot_sha256.startswith("sha256:"))

        for target in (self.theta_dir, self.root / "missing"):
            with self.subTest(target=target):
                with self.assertRaisesRegex(WeightlessError, "meta.*use 'cpu'") as raised:
                    Theta.load(target, device="meta")
                self.assertEqual(raised.exception.code, "unsupported_target")

        with self.assertRaises(WeightlessError) as hub_error:
            Theta.load("weightspacelabs/theta-200M")
        self.assertEqual(hub_error.exception.code, "invalid_model")

    def test_snapshot_validation(self):
        with tempfile.TemporaryDirectory() as temporary:
            sandbox = Path(temporary)
            unsafe_dir = write_tiny_theta(sandbox / "unsafe")
            (unsafe_dir / "hook.py").write_text("raise RuntimeError('unsafe')\n", encoding="utf-8")
            with self.assertRaises(WeightlessError) as unsafe:
                Theta.load(unsafe_dir)
            self.assertEqual(unsafe.exception.code, "invalid_model")

            missing_dir = write_tiny_theta(sandbox / "missing-weight")
            weights_file = missing_dir / "model" / "model.safetensors"
            tensors = self.stack["load_file"](weights_file)
            dropped = next(iter(sorted(tensors)))
            weights_file.unlink()
            remaining = {key: value for key, value in tensors.items() if key != dropped}
            self.stack["save_file"](remaining, weights_file, metadata={"format": "pt"})
            with self.assertRaisesRegex(WeightlessError, re.escape(dropped)) as missing:
                Theta.load(missing_dir)
            self.assertEqual(missing.exception.code, "invalid_model")

            # A leftover sharded export must not mask a missing weight in the active file.
            shard = "model-00001-of-00001.safetensors"
            self.stack["save_file"](tensors, weights_file.with_name(shard), metadata={"format": "pt"})
            index = {"metadata": {}, "weight_map": dict.fromkeys(tensors, shard)}
            weights_file.with_suffix(".safetensors.index.json").write_text(json.dumps(index))
            with self.assertRaises(WeightlessError):
                Theta.load(missing_dir)
            weights_file.unlink()
            self.assertEqual(Theta.load(missing_dir).device.type, "cpu")

            escaped_dir = write_tiny_theta(sandbox / "escaped-shard")
            (escaped_dir / "model" / "model.safetensors").unlink()
            (escaped_dir / "model" / "model.safetensors.index.json").write_text(
                json.dumps({"weight_map": {dropped: "../outside.safetensors"}}),
                encoding="utf-8",
            )
            with self.assertRaises(WeightlessError) as escaped:
                Theta.load(escaped_dir)
            self.assertEqual(escaped.exception.code, "invalid_model")

    def test_latent_edit_roundtrip_and_save(self):
        torch = self.stack["torch"]
        model = WeightModel.load(self.model_dir)
        original = {name: tensor.clone() for name, tensor in model.weights.items()}
        original_wte_ptr = model.weights["transformer.wte.weight"].data_ptr()
        self.assertEqual(original_wte_ptr, model.weights["lm_head.weight"].data_ptr())

        encoded = self.theta.encode(model)
        self.assertEqual(encoded.parameter_names, tuple(model.weights))
        self.assertFalse(encoded.latents[0].is_inference())

        branched = encoded.clone()
        branched.latents[0].mul_(0.95)
        self.assertFalse(torch.equal(branched.latents[0], encoded.latents[0]))

        preview = self.theta.decode(branched)
        self.assertEqual(set(preview), set(model.weights))
        self.assertTrue(torch.equal(preview["transformer.wte.weight"], preview["lm_head.weight"]))
        for name, before in original.items():
            self.assertTrue(torch.equal(model.weights[name], before))

        applied = self.theta.decode(branched, model)
        self.assertEqual(model.weights["transformer.wte.weight"].data_ptr(), original_wte_ptr)
        self.assertEqual(model.weights["lm_head.weight"].data_ptr(), original_wte_ptr)
        self.assertFalse(model.model.training)
        for name in model.weights:
            self.assertEqual(model.weights[name].dtype, torch.float32)
            self.assertFalse(model.weights[name].requires_grad)
            self.assertTrue(torch.equal(model.weights[name].cpu(), applied[name]))

        metrics = model.evaluate(CASES)
        self.assertIsInstance(metrics["loss"], float)

        with tempfile.TemporaryDirectory() as temporary:
            checkpoint = Path(temporary) / "theta-checkpoint"
            receipt = model.save(checkpoint)
            self.assertEqual(receipt["state"], "published")
            reloaded = WeightModel.load(checkpoint)
            for name in model.weights:
                self.assertTrue(torch.equal(reloaded.weights[name].cpu(), model.weights[name].cpu()))
            self.assertEqual(
                reloaded.weights["transformer.wte.weight"].data_ptr(),
                reloaded.weights["lm_head.weight"].data_ptr(),
            )

    def test_conditioning(self):
        torch = self.stack["torch"]
        theta_no_lape = Theta.load(self.theta_no_lape_dir, device="cpu")
        model = WeightModel.load(self.model_dir)

        with self.assertRaises(WeightlessError) as missing_lape:
            theta_no_lape.encode(model)
        self.assertEqual(missing_lape.exception.code, "invalid_conditioning")

        torch.manual_seed(11)
        lape = {name: torch.randn(512) for name in model.weights}
        encoded = theta_no_lape.encode(model, lape=lape)

        null_decoded = theta_no_lape.decode(encoded)
        description = torch.randn(4096)
        guided_decoded = theta_no_lape.decode(encoded, description=description)

        changed = any(
            not torch.equal(null_decoded[name], guided_decoded[name])
            for name in model.weights
        )
        self.assertTrue(changed)

        with self.assertRaises(WeightlessError) as short_desc:
            theta_no_lape.decode(encoded, description=torch.randn(16))
        self.assertEqual(short_desc.exception.code, "invalid_conditioning")

    def test_invalid_latents(self):
        torch = self.stack["torch"]
        model = WeightModel.load(self.model_dir)
        before = {name: tensor.clone() for name, tensor in model.weights.items()}
        encoded = self.theta.encode(model)

        nonfinite = encoded.clone()
        nonfinite.latents[0][0, 0] = float("nan")
        with self.assertRaises(WeightlessError) as caught_nan:
            self.theta.decode(nonfinite, model)
        self.assertEqual(caught_nan.exception.code, "nonfinite")

        wrong_shape = encoded.clone()
        wrong_shape.latents[0] = torch.zeros(4, 128)
        with self.assertRaises(WeightlessError) as caught_shape:
            self.theta.decode(wrong_shape, model)
        self.assertEqual(caught_shape.exception.code, "invalid_latents")

        for name, expected in before.items():
            self.assertTrue(torch.equal(model.weights[name], expected))

        editing = _stack()
        with tempfile.TemporaryDirectory() as temporary:
            other_dir = Path(temporary) / "other-lm"
            other_dir.mkdir()
            backend = editing["backend"](editing["word_level"](
                {"<unk>": 0, "a": 1, "b": 2, "c": 3, "d": 4}, unk_token="<unk>"))
            backend.pre_tokenizer = editing["whitespace"]()
            tokenizer = editing["tokenizer"](
                tokenizer_object=backend, unk_token="<unk>", eos_token="d", pad_token="d")
            config = editing["config"](
                vocab_size=5, n_positions=32, n_embd=24, n_layer=1, n_head=2, n_inner=48,
                bos_token_id=4, eos_token_id=4, pad_token_id=4, tie_word_embeddings=True)
            editing["model"](config).save_pretrained(other_dir)
            tokenizer.save_pretrained(other_dir)
            other_model = WeightModel.load(other_dir)
            other_before = {name: tensor.clone() for name, tensor in other_model.weights.items()}

            with self.assertRaises(WeightlessError) as mismatch:
                self.theta.decode(encoded, other_model)
            self.assertEqual(mismatch.exception.code, "invalid_model")
            for name, expected in other_before.items():
                self.assertTrue(torch.equal(other_model.weights[name], expected))

    def test_target_tied_weights(self):
        torch = self.stack["torch"]
        source = WeightModel.load(self.model_dir)
        target = WeightModel.load(self.model_dir)
        source.model.lm_head.weight = torch.nn.Parameter(source.model.lm_head.weight.detach().clone())
        encoded = self.theta.encode(source)
        before = {name: tensor.clone() for name, tensor in target.weights.items()}

        with self.assertRaisesRegex(WeightlessError, "tied"):
            self.theta.decode(encoded, target)
        for name, expected in before.items():
            self.assertTrue(torch.equal(target.weights[name], expected))

    def test_program_execution(self):
        torch = self.stack["torch"]
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            program = root / "theta_edit.py"
            program.write_text(
                EDIT_PROGRAM_TEMPLATE.format(theta_dir=str(self.theta_dir)),
                encoding="utf-8",
            )
            output = root / "run-out"
            receipt = execute_program(
                program,
                model_path=self.model_dir,
                output=output,
                device="cpu",
                cases=CASES,
            )

            self.assertEqual(receipt["state"], "published")
            self.assertEqual(receipt["phases"], ["ready", "running", "staging", "verified", "published"])
            self.assertIsNotNone(receipt["baseline"]["loss"])
            self.assertIsNotNone(receipt["candidate"]["loss"])
            published = WeightModel.load(output / "checkpoint")
            original = WeightModel.load(self.model_dir)
            self.assertEqual(
                published.weights["transformer.wte.weight"].data_ptr(),
                published.weights["lm_head.weight"].data_ptr(),
            )
            self.assertFalse(
                torch.equal(
                    published.weights["transformer.ln_f.weight"],
                    original.weights["transformer.ln_f.weight"],
                )
            )


if __name__ == "__main__":
    unittest.main()

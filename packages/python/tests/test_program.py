"""Trusted Python execution publishes only a verified checkpoint."""
import hashlib
import json
import os
import subprocess
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_editing import _files, _stack, write_tiny_model
from wsm import WeightModel, execute_program
from wsm.errors import WeightlessError


CASES = [{"prompt": "a b", "target": "c"}, {"prompt": "a", "target": "b"}]


def _write(path, text):
    path.write_text(text)
    return path


class SnapshotManifestTests(unittest.TestCase):
    def test_rehashes_only_changed_files(self):
        from wsm._snapshot import _Snapshot

        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        source = root / "source"
        source.mkdir()
        weights = _write(root / "blob", "before")
        (source / "weights").symlink_to(weights)
        config = _write(source / "config", "config")
        cache = root / "cache"
        self.enterContext(patch.dict(os.environ, {"XDG_CACHE_HOME": str(cache)}))

        hash_file = self.enterContext(patch("hashlib.file_digest", wraps=hashlib.file_digest))
        first = _Snapshot.load(source, verify_full=False)
        self.assertEqual(hash_file.call_count, 2)

        hash_file.reset_mock()
        unchanged = _Snapshot.load(source, verify_full=False)
        self.assertEqual(hash_file.call_count, 0)
        self.assertEqual(first.sha256, unchanged.sha256)

        original = weights.stat()
        replacement = _write(root / "replacement", "after!")
        os.utime(replacement, ns=(original.st_atime_ns, original.st_mtime_ns))
        replacement.replace(weights)
        changed = _Snapshot.load(source, verify_full=False)
        self.assertEqual(hash_file.call_count, 1)
        self.assertNotEqual(changed.sha256, first.sha256)

        hash_file.reset_mock()
        full = _Snapshot.load(source, verify_full=True)
        self.assertEqual(hash_file.call_count, 2)
        self.assertEqual(full.sha256, changed.sha256)

        config.unlink()
        removed = _Snapshot.load(source, verify_full=False)
        file_digest = hashlib.sha256(b"after!").hexdigest()
        canonical = ('{"weights":"' + file_digest + '"}').encode()
        self.assertEqual(removed.sha256, "sha256:" + hashlib.sha256(canonical).hexdigest())
        manifest, = (cache / "wsm" / "snapshots").glob("*.json")
        self.assertEqual(set(json.loads(manifest.read_text())["files"]), {"weights"})


class BoundaryTests(unittest.TestCase):
    def test_existing_output_file_and_directory_are_unchanged(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            program = _write(root / "edit.py", "def edit(model):\n    pass\n")
            output = root / "output"
            output.write_text("safe")
            with self.assertRaises(WeightlessError) as caught:
                execute_program(program, model_path=root, output=output, cases=CASES)
            self.assertEqual(caught.exception.code, "output_exists")
            self.assertEqual(output.read_text(), "safe")
            directory = root / "directory"
            directory.mkdir()
            marker = directory / "keep.txt"
            marker.write_text("keep")
            before = _files(directory)
            with self.assertRaises(WeightlessError) as again:
                execute_program(program, model_path=root, output=directory, cases=CASES)
            self.assertEqual(again.exception.code, "output_exists")
            self.assertEqual(_files(directory), before)
            self.assertFalse((directory / "run.json").exists())
            self.assertFalse((directory / "checkpoint").exists())

    def test_invalid_cases_and_missing_program_create_no_output(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            program = _write(root / "edit.py", "def edit(model):\n    pass\n")
            output = root / "output"
            with self.assertRaises(WeightlessError) as caught:
                execute_program(program, model_path=root, output=output, cases=[{"prompt": 1, "target": "b"}])
            self.assertEqual(caught.exception.code, "invalid_cases")
            self.assertFalse(output.exists())
            missing = root / "missing.py"
            with self.assertRaises(WeightlessError):
                execute_program(missing, model_path=root, output=output, cases=CASES)
            self.assertFalse(output.exists())

    def test_syntax_error_records_failure_without_a_checkpoint(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            model = root / "model"
            model.mkdir()
            program = _write(root / "edit.py", "def edit(model)\n    pass\n")
            output = root / "output"
            with self.assertRaises(SyntaxError):
                execute_program(program, model_path=model, output=output)
            journal = json.loads((output / "run.json").read_text())
            self.assertEqual(journal["state"], "failure")
            self.assertEqual(journal["phases"], ["ready", "running", "failure"])
            self.assertEqual(journal["error"]["type"], "SyntaxError")
            self.assertEqual(journal["case_count"], 0)
            empty_cases_digest = hashlib.sha256(b"[]").hexdigest()
            self.assertEqual(journal.get("cases_sha256"), "sha256:" + empty_cases_digest)
            self.assertIsNone(journal["baseline"])
            self.assertIsNone(journal["checkpoint"])
            self.assertNotIn("published", journal["phases"])
            self.assertFalse((output / "checkpoint").exists())
            self.assertNotIn("NaN", (output / "run.json").read_text())
            self.assertNotIn("Infinity", (output / "run.json").read_text())

    def test_unreadable_snapshot_records_failure_without_a_checkpoint(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            model = root / "model"
            model.mkdir()
            program = _write(root / "edit.py", "def edit(model):\n    raise AssertionError('edit ran')\n")
            output = root / "output"
            with self.assertRaises(WeightlessError):
                execute_program(program, model_path=model, output=output, cases=CASES)
            journal = json.loads((output / "run.json").read_text())
            self.assertEqual(journal["state"], "failure")
            self.assertNotIn("published", journal["phases"])
            self.assertFalse((output / "checkpoint").exists())
            self.assertFalse(list(output.glob(".wsm-stage-*")))
            self.assertTrue(journal["source_sha256"].startswith("sha256:"))
            self.assertEqual(journal["source_sha256"], "sha256:" + hashlib.sha256(program.read_bytes()).hexdigest())


class ProgramTests(unittest.TestCase):
    def test_identity_tracks_bytes(self):
        program = _write(self.root / "edit.py", "def edit(model):\n    pass\n")
        first = execute_program(program, model_path=self.source, output=self.root / "first")
        _write(self.source / "extra.txt", "new snapshot bytes")
        second = execute_program(program, model_path=self.source, output=self.root / "second")

        self.assertRegex(first.get("source_snapshot_sha256", ""), r"^sha256:[0-9a-f]{64}$")
        self.assertEqual(first["model"], second["model"])
        self.assertNotEqual(first["source_snapshot_sha256"], second["source_snapshot_sha256"])

    def test_index_requires_tracked_weights(self):
        from safetensors import safe_open

        weights = self.source / "model.safetensors"
        with safe_open(weights, framework="pt") as source:
            shards = {key: "../weights.safetensors" for key in source.keys()}
        index = {"metadata": {}, "weight_map": shards}
        weights.rename(self.root / "weights.safetensors")
        _write(self.source / "model.safetensors.index.json", json.dumps(index))

        with self.assertRaisesRegex(WeightlessError, "outside the source snapshot"):
            WeightModel.load(self.source)

    def test_source_edit_blocks_publication(self):
        marker = _write(self.source / "extra.txt", "before")
        program = _write(
            self.root / "edit.py",
            "from pathlib import Path\n\ndef edit(model):\n"
            f"    Path({str(marker)!r}).write_text('after!')\n",
        )
        output = self.root / "run"
        with self.assertRaisesRegex(WeightlessError, "Source snapshot changed") as caught:
            execute_program(program, model_path=self.source, output=output)

        self.assertEqual(caught.exception.code, "source_snapshot_changed")
        journal = json.loads((output / "run.json").read_text())
        self.assertEqual(journal["state"], "failure")
        self.assertNotIn("published", journal["phases"])
        artifacts = {entry.name for entry in output.iterdir()}
        self.assertEqual(artifacts, {"run.json", "stdout.txt", "stderr.txt"})

    def test_force_hashes_matching_metadata(self):
        marker = _write(self.source / "extra.txt", "before")
        model = WeightModel.load(self.source)
        original = marker.stat()
        marker.write_text("after!")
        os.utime(marker, ns=(original.st_atime_ns, original.st_mtime_ns))

        destination = self.root / "stale"
        with self.assertRaisesRegex(WeightlessError, "Source snapshot changed"):
            WeightModel.load(self.source).save(destination)
        self.assertFalse(destination.exists())

        result = self._run_cli("def edit(model):\n    pass\n", "full", "--verify-full")
        self.assertEqual(result.returncode, 0, result.stderr)
        receipt = json.loads(result.stdout)
        self.assertNotEqual(receipt["source_snapshot_sha256"], model.source_snapshot_sha256)

    def test_restore_blocks_publish(self):
        from safetensors.torch import load_file, save

        weights = self.source / "model.safetensors"
        restored = self.root / "restored.safetensors"
        restored.write_bytes(weights.read_bytes())
        original = weights.stat()
        baseline = WeightModel.load(self.source).source_snapshot_sha256

        tensors = load_file(weights)
        tensors["transformer.ln_f.weight"][0] = 123.0
        replacement = save(tensors, metadata={"format": "pt"})
        self.assertEqual(len(replacement), original.st_size)
        weights.write_bytes(replacement)
        os.utime(weights, ns=(original.st_atime_ns, original.st_mtime_ns))

        program = _write(
            self.root / "edit.py",
            "import os\n\ndef edit(model):\n"
            "    assert model.weights['transformer.ln_f.weight'][0].item() == 123.0\n"
            f"    os.replace({str(restored)!r}, {str(weights)!r})\n",
        )
        output = self.root / "run"
        with self.assertRaisesRegex(WeightlessError, "Source snapshot changed"):
            execute_program(program, model_path=self.source, output=output)

        receipt = json.loads((output / "run.json").read_text())
        self.assertEqual(receipt["source_snapshot_sha256"], baseline)
        self.assertEqual(receipt["state"], "failure")
        self.assertFalse((output / "checkpoint").exists())

    def _run_cli(self, source, output, *options):
        program = _write(self.root / "edit.py", source)
        cases = _write(self.root / "cases.json", json.dumps(CASES))
        command = [
            sys.executable, "-m", "wsm", "execute", str(program),
            "--model", str(self.source),
            "--cases", str(cases),
            "--output", output,
            *options,
        ]
        return subprocess.run(
            command, cwd=self.root, capture_output=True, text=True,
            env={**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[1] / "src")})

    def test_relative_output_stays_at_requested_location_after_chdir(self):
        elsewhere = self.root / "elsewhere"
        elsewhere.mkdir()
        result = self._run_cli(
            "import os\ndef edit(model):\n    os.chdir(" + repr(str(elsewhere)) + ")\n"
            "    model.weights['transformer.ln_f.weight'].mul_(0.95)\n", "output")
        self.assertEqual(result.returncode, 0, result.stderr)
        output = self.root / "output"
        self.assertEqual(json.loads((output / "run.json").read_text())["state"], "published")
        WeightModel.load(output / "checkpoint")
        self.assertFalse((elsewhere / "output").exists())

    def test_system_exit_zero_is_a_failed_cli_run(self):
        result = self._run_cli("import sys\ndef edit(model):\n    sys.exit(0)\n", "output")
        self.assertNotEqual(result.returncode, 0)
        output = self.root / "output"
        self.assertEqual(json.loads((output / "run.json").read_text())["state"], "failure")
        self.assertEqual(json.loads(result.stderr.splitlines()[-1])["error"]["type"], "SystemExit")
        self.assertFalse((output / "checkpoint").exists())

    def test_cli_scores_the_saved_checkpoint_without_temporary_hooks(self):
        result = self._run_cli(
            "def edit(model):\n"
            "    def boost_token(module, inputs, output):\n"
            "        output.logits[..., 3] += 100\n"
            "    model.model.register_forward_hook(boost_token)\n"
            "    model.model.train()\n",
            "run",
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        output = self.root / "run"
        receipt = json.loads((output / "run.json").read_text())
        self.assertEqual(json.loads(result.stdout), receipt)
        self.assertEqual(receipt["state"], "published")
        reloaded = WeightModel.load(output / "checkpoint").evaluate(CASES)
        self.assertEqual(receipt["candidate"], reloaded)
        self.assertEqual(receipt["baseline"], reloaded)

    def test_checkpoint_created_during_edit_is_preserved_and_run_fails(self):
        output = self.root / "run"
        checkpoint = output / "checkpoint"
        program = _write(
            self.root / "edit.py",
            "from pathlib import Path\n"
            "def edit(model):\n"
            f"    checkpoint = Path({str(checkpoint)!r})\n"
            "    checkpoint.mkdir()\n"
            "    (checkpoint / 'keep').write_text('original')\n",
        )
        with self.assertRaises(WeightlessError) as caught:
            execute_program(program, model_path=self.source, output=output, cases=CASES)
        self.assertEqual(caught.exception.code, "export_exists")
        self.assertEqual((checkpoint / "keep").read_text(), "original")
        journal = json.loads((output / "run.json").read_text())
        self.assertEqual(journal["state"], "failure")
        self.assertEqual(journal["error"]["message"], str(caught.exception))
        self.assertEqual(journal["phases"], ["ready", "running", "failure"])
        self.assertIsNone(journal["candidate"])
        self.assertIsNone(journal["checkpoint"])

    def test_checkpoint_collision_at_rename_records_failure(self):
        from wsm._publication import _publish

        def occupy_destination(staged, destination):
            destination.mkdir()
            _publish(staged, destination)

        output = self.root / "run"
        program = _write(self.root / "edit.py", textwrap_edit())
        with patch("wsm._publication._publish", occupy_destination):
            with self.assertRaises(WeightlessError) as caught:
                execute_program(program, model_path=self.source, output=output, cases=CASES)
        self.assertEqual(caught.exception.code, "export_exists")
        journal = json.loads((output / "run.json").read_text())
        self.assertEqual(journal["state"], "failure")
        self.assertEqual(journal["error"]["message"], str(caught.exception))
        self.assertEqual(journal["phases"], ["ready", "running", "staging", "verified", "failure"])
        self.assertIsNotNone(journal["candidate"])
        self.assertIsNone(journal["checkpoint"])
        self.assertEqual(list((output / "checkpoint").iterdir()), [])
        self.assertFalse(list(output.glob(".wsm-stage-*")))

    def test_interrupt_after_checkpoint_rename_keeps_verified_receipt(self):
        from wsm._publication import _publish

        def publish_then_interrupt(staged, destination):
            _publish(staged, destination)
            raise KeyboardInterrupt()

        output = self.root / "run"
        program = _write(self.root / "edit.py", textwrap_edit())
        with patch("wsm._publication._publish", publish_then_interrupt):
            with self.assertRaises(KeyboardInterrupt):
                execute_program(program, model_path=self.source, output=output, cases=CASES)
        journal = json.loads((output / "run.json").read_text())
        self.assertEqual(journal["state"], "verified")
        self.assertIsNone(journal["error"])
        self.assertEqual(journal["candidate"], WeightModel.load(output / "checkpoint").evaluate(CASES))

    def test_cli_rejects_deferred_edits(self):
        programs = {
            "coroutine": "async def edit(model):\n    raise RuntimeError('edit body ran')\n",
            "returned_coroutine": (
                "async def deferred():\n    raise RuntimeError('edit body ran')\n"
                "def edit(model):\n    return deferred()\n"
            ),
            "started_coroutine": (
                "from types import coroutine\n"
                "@coroutine\n"
                "def suspend():\n    yield\n"
                "async def deferred():\n"
                "    try:\n        await suspend()\n"
                "    finally:\n        raise KeyboardInterrupt\n"
                "def edit(model):\n"
                "    pending = deferred()\n"
                "    pending.send(None)\n"
                "    return pending\n"
            ),
            "generator": "def edit(model):\n    raise RuntimeError('edit body ran')\n    yield\n",
            "async_generator": (
                "async def edit(model):\n    raise RuntimeError('edit body ran')\n    yield\n"
            ),
        }
        for name, source in programs.items():
            with self.subTest(edit=name):
                result = self._run_cli(source, name)
                output = self.root / name
                journal = json.loads((output / "run.json").read_text())
                self.assertEqual((result.returncode, journal["state"]), (1, "failure"))
                self.assertEqual(journal["phases"], ["ready", "running", "failure"])
                self.assertIsNone(journal["candidate"])
                self.assertIsNone(journal["checkpoint"])
                self.assertFalse((output / "checkpoint").exists())

                error = json.loads(result.stderr.splitlines()[-1])["error"]
                self.assertEqual(error["code"], "invalid_program")
                self.assertIn("must run synchronously", journal["error"]["message"])
                self.assertNotIn("was never awaited", journal["stderr"]["text"])
                self.assertNotIn("was never awaited", result.stderr)

    def test_executes_the_captured_source_when_file_changes_during_loading(self):
        from unittest.mock import patch
        program = _write(self.root / "edit.py", textwrap_edit())
        digest = "sha256:" + hashlib.sha256(program.read_bytes()).hexdigest()
        load = WeightModel.load

        def changed_source(*args, **kwargs):
            program.write_text('raise RuntimeError("changed after admission")')
            return load(*args, **kwargs)

        with patch.object(WeightModel, 'load', side_effect=changed_source):
            result = execute_program(program, model_path=self.source, output=self.root / 'captured', cases=CASES)
        self.assertEqual(result['state'], 'published')
        self.assertEqual(result['source_sha256'], digest)

    def setUp(self):
        self.tmp = None
        if _stack() is None:
            self.skipTest("torch, transformers, and tokenizers unavailable")
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.enterContext(patch.dict(os.environ, {"XDG_CACHE_HOME": str(self.root / "cache")}))
        self.source = write_tiny_model(self.root / "source")

    def tearDown(self):
        if self.tmp is not None:
            self.tmp.cleanup()

    def test_published_run_preserves_baseline_and_writes_the_edited_tensor(self):
        import torch
        program = _write(self.root / "edit.py", textwrap_edit())
        cases = CASES
        baseline = WeightModel.load(self.source).evaluate(cases)
        source_files = _files(self.source)
        output = self.root / "run"
        result = execute_program(program, model_path=self.source, output=output, device="cpu", cases=cases)

        receipt_text = (output / "run.json").read_text()
        journal = json.loads(receipt_text)
        self.assertEqual(result["state"], "published")
        self.assertEqual(result["phases"], ["ready", "running", "staging", "verified", "published"])
        self.assertEqual(journal, result)

        self.assertEqual(journal["case_count"], 2)

        normalized_cases = b'[{"prompt":"a b","target":"c"},{"prompt":"a","target":"b"}]'
        expected_digest = "sha256:" + hashlib.sha256(normalized_cases).hexdigest()
        self.assertEqual(journal.get("cases_sha256"), expected_digest)

        self.assertNotIn('"prompt"', receipt_text)
        self.assertNotIn('"target"', receipt_text)

        self.assertEqual(result["baseline"], baseline)
        self.assertEqual(result["source_sha256"], "sha256:" + hashlib.sha256(program.read_bytes()).hexdigest())
        self.assertNotIn("accepted", result)
        self.assertNotIn("selection", result)
        self.assertEqual(_files(self.source), source_files)
        self.assertIn("out-marker", result["stdout"]["text"])
        self.assertIn("err-marker", result["stderr"]["text"])
        changed = WeightModel.load(output / "checkpoint")
        fresh = WeightModel.load(self.source)
        expected = fresh.weights["transformer.ln_f.weight"].clone()
        expected[:16].mul_(0.95)
        self.assertTrue(torch.equal(changed.weights["transformer.ln_f.weight"], expected))
        self.assertTrue(torch.equal(
            changed.weights["transformer.wpe.weight"], fresh.weights["transformer.wpe.weight"]))
        self.assertEqual(result["candidate"], changed.evaluate(cases))
        self.assertNotEqual(result["baseline"]["loss"], result["candidate"]["loss"])
        self.assertEqual(
            changed.weights["lm_head.weight"].data_ptr(),
            changed.weights["transformer.wte.weight"].data_ptr())
        self.assertTrue((output / "checkpoint" / "model.safetensors").is_file())
        self.assertFalse(list(output.glob(".wsm-stage-*")))
        json.dumps(result, allow_nan=False)
        checkpoint_files = _files(output / "checkpoint")
        with self.assertRaises(WeightlessError) as caught:
            execute_program(program, model_path=self.source, output=output, cases=cases)
        self.assertEqual(caught.exception.code, "output_exists")
        self.assertEqual(_files(output / "checkpoint"), checkpoint_files)
        self.assertEqual(json.loads((output / "run.json").read_text())["state"], "published")

    def test_import_error_does_not_publish(self):
        program = _write(self.root / "edit.py", "import wsm_test_missing_module_zz\n\ndef edit(model):\n    pass\n")
        output = self.root / "run"
        with self.assertRaises(ModuleNotFoundError):
            execute_program(program, model_path=self.source, output=output, cases=CASES)
        journal = json.loads((output / "run.json").read_text())
        self.assertEqual(journal["state"], "failure")
        self.assertEqual(journal["error"]["type"], "ModuleNotFoundError")
        self.assertIsNotNone(journal["baseline"])
        self.assertIsNone(journal["candidate"])
        self.assertNotIn("published", journal["phases"])
        self.assertFalse((output / "checkpoint").exists())

    def test_edit_exception_keeps_baseline_stdout_and_no_checkpoint(self):
        program = _write(
            self.root / "edit.py",
            "def edit(model):\n    print('before-fail')\n    raise RuntimeError('nope')\n")
        output = self.root / "run"
        with self.assertRaises(RuntimeError):
            execute_program(program, model_path=self.source, output=output, cases=CASES)
        journal = json.loads((output / "run.json").read_text())
        self.assertEqual(journal["state"], "failure")
        self.assertEqual(journal["phases"], ["ready", "running", "failure"])
        losses = [row["target_nll"] for row in journal["baseline"]["cases"]]
        self.assertEqual(journal["baseline"]["loss"], sum(losses) / len(losses))
        self.assertIsNone(journal["candidate"])
        self.assertIn("before-fail", journal["stdout"]["text"])
        self.assertEqual(journal["error"]["message"], "nope")
        self.assertFalse((output / "checkpoint").exists())
        self.assertFalse(list(output.glob(".wsm-stage-*")))

    def test_interrupt_during_edit_does_not_publish(self):
        program = _write(self.root / "edit.py", "def edit(model):\n    raise KeyboardInterrupt()\n")
        output = self.root / "run"
        with self.assertRaises(KeyboardInterrupt):
            execute_program(program, model_path=self.source, output=output, cases=CASES)
        journal = json.loads((output / "run.json").read_text())
        self.assertEqual(journal["state"], "interrupted")
        self.assertEqual(journal["phases"], ["ready", "running", "interrupted"])
        self.assertIsNotNone(journal["baseline"])
        self.assertIsNone(journal["candidate"])
        self.assertFalse((output / "checkpoint").exists())
        self.assertFalse(list(output.glob(".wsm-stage-*")))

    def test_nonfinite_edit_does_not_publish(self):
        program = _write(
            self.root / "edit.py",
            "def edit(model):\n"
            "    model.weights['transformer.ln_f.weight'].fill_(float('nan'))\n")
        output = self.root / "run"
        with self.assertRaises(WeightlessError) as caught:
            execute_program(program, model_path=self.source, output=output, cases=CASES)
        self.assertEqual(caught.exception.code, "nonfinite")
        journal = json.loads((output / "run.json").read_text())
        self.assertEqual(journal["state"], "failure")
        self.assertIsNotNone(journal["baseline"])
        self.assertIsNone(journal["candidate"])
        self.assertFalse((output / "checkpoint").exists())
        json.dumps(journal, allow_nan=False)

    def test_nonfinite_checkpoint_loss_discards_staging(self):
        # The weights are finite, but the product in the output layer overflows.
        program = _write(
            self.root / "edit.py",
            "def edit(model):\n"
            "    model.weights['transformer.ln_f.weight'].zero_()\n"
            "    model.weights['transformer.ln_f.bias'].fill_(1e30)\n"
            "    model.weights['lm_head.weight'][0].fill_(1e30)\n",
        )
        output = self.root / "run"
        with self.assertRaisesRegex(WeightlessError, "Nonfinite target loss") as caught:
            execute_program(program, model_path=self.source, output=output, cases=CASES)
        self.assertEqual(caught.exception.code, "nonfinite")
        journal = json.loads((output / "run.json").read_text())
        self.assertEqual(journal["state"], "failure")
        self.assertEqual(journal["phases"], ["ready", "running", "staging", "failure"])
        self.assertIsNotNone(journal["baseline"])
        self.assertIsNone(journal["candidate"])
        self.assertIsNone(journal["checkpoint"])
        self.assertFalse((output / "checkpoint").exists())
        self.assertFalse(list(output.glob(".wsm-stage-*")))


def textwrap_edit():
    return (
        "def edit(model):\n"
        "    print('out-marker')\n"
        "    import sys\n"
        "    print('err-marker', file=sys.stderr)\n"
        "    model.weights['transformer.ln_f.weight'][:16].mul_(0.95)\n"
    )


if __name__ == "__main__":
    unittest.main()

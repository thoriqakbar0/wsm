"""Bounded, offline Inkling comparison. Requires gepa==0.1.4 and inkling_probe's stack.

Run scripts/inkling_gepa.py BASE LOCAL_JUDGE NEW_DIRECTORY --seconds N.
The judge must be the local Qwen3 4B Instruct 2507 snapshot. No network calls,
training, automatic selection, or checkpoint export.
"""

import argparse
from contextlib import contextmanager
import hashlib
from itertools import product
import json
from pathlib import Path
import random
import time

from gepa.optimize_anything import EngineConfig, GEPAConfig, ReflectionConfig, optimize_anything
import torch
from transformers import AutoTokenizer

from inkling_judge import FACTS, LISTENERS, RULES, LocalJudge, score
from inkling_packed import load_model
from inkling_probe import CASES, DIRECT, LIMIT, WEIGHT, _save
from wsm.editing import WeightModel

LAYERS = (12, 8, 16, 20, 22)
STARTS = (0, 576, 1152, 1728, 2296)
SCALES = (1.01, 0.99, 1.02, 0.98, 1.04, 0.96)
HYPOTHESIS = "Small changes to attention output rows may reduce repetition and improve register."


def _edit(layer, start, scale):
    tensor = WEIGHT.replace(".12.", f".{layer}.")
    return f"scale {tensor} {start}:{start + 8} {scale:.2f}"


def edit_scope():
    return [_edit(*args) for args in product(LAYERS, STARTS, SCALES)]


def fixed_sweep():
    return [_edit(layer, start, scale)
            for start, layer, scale in product(STARTS, LAYERS, SCALES[:2])]


def parse_edit(text):
    if text not in edit_scope():
        raise ValueError("Outside the permitted scope")
    _, tensor, rows, scale = text.split()
    return tensor, int(rows.split(":")[0]), float(scale)


@contextmanager
def temporary_edit(handle, text):
    name, start, factor = parse_edit(text)
    weight = handle.weights[name]
    if weight.shape != (2304, 3072) or weight.dtype != torch.bfloat16:
        raise ValueError("Unexpected projection")
    original = weight.clone()
    rows = weight[start:start + 8]
    try:
        rows.mul_(factor)
        changed = (rows != original[start:start + 8]).sum().item()
        if not changed or not torch.isfinite(rows).all():
            raise ValueError("Invalid weight update")
        yield changed
    finally:
        rows.copy_(original[start:start + 8])
        if not torch.equal(original.view(torch.uint8), weight.view(torch.uint8)):
            raise RuntimeError("Projection did not return to the original bytes")


class Comparison:
    def __init__(self, model, judge, cases):
        self.model = model
        self.judge = judge
        self.cases = cases
        chats = [[{"role": "user", "content": c["prompt"]}] for c in cases]
        tokenizer = model.tokenizer
        texts = tokenizer.apply_chat_template(
            chats, tokenize=False, reasoning_effort="none", add_generation_prompt=True,
        )
        tokenizer.padding_side = "left"
        tokenizer.pad_token = "<|endoftext|>"
        self.inputs = tokenizer(
            [t + DIRECT for t in texts], add_special_tokens=False, padding=True,
            return_tensors="pt", return_token_type_ids=False,
        ).to(model.device)
        self.stop = model.model.generation_config.eos_token_id
        if self.stop != tokenizer.convert_tokens_to_ids("<|content_model_end_sampling|>"):
            raise ValueError("Stop token mismatch")

    @torch.no_grad()
    def generate(self):
        output = self.model.model.generate(
            **self.inputs, do_sample=False, max_new_tokens=LIMIT, use_cache=True,
        )
        width = self.inputs.input_ids.shape[1]
        return [row[:row.index(self.stop) + 1] if self.stop in row else row
                for row in output[:, width:].tolist()]

    def assess(self, tokens):
        replies = self.model.tokenizer.batch_decode(tokens, skip_special_tokens=True)
        grades = self.judge.grade(self.cases, replies)
        return dict(tokens=tokens, replies=replies, grades=grades, **score(grades),
                    truncated=[row[-1] != self.stop for row in tokens])


def options(parent, tried, rng):
    available = [s for s in edit_scope() if s not in tried]
    nearby = [s for s in available if s.split()[1:3] == parent.split()[1:3]]
    pool = nearby + rng.sample([s for s in available if s not in nearby], 8 - len(nearby))
    rng.shuffle(pool)
    return pool


def propose(judge, parent, feedback, alternatives, history):
    labels = "ABCDEFGH"
    choices = "\n".join(f"{c} {s}" for c, s in zip(labels, alternatives, strict=True))
    prompt = (
        f"{HYPOTHESIS} Choose the next independent experiment from the original weights. "
        "Use the public failures and scores to refine a promising edit or explore a new "
        "region if recent changes did not help. Prefer smaller changes when tied. "
        f"Parent hypothesis: {parent}\nFeedback: {feedback}\n"
        f"Recent proposals and scores: {history}\n{choices}\nAnswer one letter only."
    )
    choice, = judge.choose([prompt], labels)
    return alternatives[choice]


class Search:
    """One GEPA evaluation consumes one pair of independent attempts."""

    def __init__(self, comparison, folder, cap, baseline, attempts):
        self.comparison = comparison
        self.folder = folder
        self.cap = cap
        self.baseline = baseline
        self.attempts = attempts
        self.spent = {"fixed": 0.0, "gepa": 0.0}
        self.completed = {}
        self.rng = random.Random(42)
        self.proposal = {"seed": True}
        self.reserve = 60

    def stop(self, state):
        return len(self.completed) >= self.attempts or max(self.spent.values()) + self.reserve >= self.cap

    def mutate(self, candidate, reflective_dataset, components_to_update):
        started = time.monotonic()
        parent = candidate["edit"]
        alternatives = options(parent, self.completed, self.rng)
        history = [(key, value[0]) for key, value in list(self.completed.items())[-6:]]
        choice = propose(self.comparison.judge, parent, reflective_dataset["edit"],
                         alternatives, history)
        self.proposal = dict(source=parent, options=alternatives, feedback=reflective_dataset)
        self.spent["gepa"] += time.monotonic() - started
        return {"edit": choice}

    def attempt(self, arm, text):
        start = time.monotonic()
        number = len(self.completed) + 1
        name = f"{arm}-{number:02}"
        entry = dict(id=name, edit=text, parent="original", status="started")
        if arm == "gepa":
            entry["proposal"] = self.proposal
        _save(self.folder / f"{name}.start.json", entry)
        try:
            with temporary_edit(self.comparison.model, text) as changed:
                tokens = self.comparison.generate()
            entry["restored"] = True
            result = self.comparison.assess(tokens)
            entry.update(
                result, status="completed", changed_weights=changed,
                delta=result["score"] - self.baseline["score"],
            )
        except BaseException as error:
            entry.update(status="failed", error=type(error).__name__)
            raise
        finally:
            self.spent[arm] += time.monotonic() - start
            entry["cumulative_seconds"] = self.spent[arm]
            _save(self.folder / f"{name}.json", entry)

        print(f'{name:10} {text}   score {result["score"]:.4f}   '
              f'delta {entry["delta"]:+.4f}   {self.spent[arm]:.1f}s', flush=True)
        return result

    def evaluate(self, candidate):
        if set(candidate) != {"edit"}:
            raise ValueError("Only a single edit is allowed")
        text = candidate["edit"]
        parse_edit(text)
        if text in self.completed:
            return self.completed[text]
        if self.stop(None):
            raise RuntimeError("No budget for another pair")

        before = self.spent.copy()
        self.attempt("fixed", fixed_sweep()[len(self.completed)])
        result = self.attempt("gepa", text)
        longest = max(self.spent[arm] - before[arm] for arm in self.spent)
        self.reserve = max(self.reserve, 2 * longest)
        feedback = {
            "score": result["score"], "baseline": self.baseline["score"],
            "pairs": result["pairs"],
            "failures": {
                str(n): grade["reasons"]
                for n, grade in enumerate(result["grades"], 1) if grade["reasons"]
            },
        }
        self.completed[text] = (result["score"], feedback)
        return self.completed[text]

    def run(self):
        config = GEPAConfig(
            engine=EngineConfig(
                max_candidate_proposals=self.attempts - 1, parallel=False,
                cache_evaluation=True, acceptance_criterion="improvement_or_equal", seed=42,
            ),
            reflection=ReflectionConfig(reflection_lm=None, custom_candidate_proposer=self.mutate),
            stop_callbacks=[self.stop],
        )
        optimize_anything(seed_candidate={"edit": fixed_sweep()[0]},
                          evaluator=self.evaluate, config=config)


def fingerprint(folder):
    digest = hashlib.sha256()
    for path in sorted(folder.iterdir()):
        if path.suffix not in (".safetensors", ".json", ".jinja"):
            continue
        with path.open("rb") as stream:
            digest.update(path.name.encode())
            digest.update(hashlib.file_digest(stream, "sha256").digest())
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("judge", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seconds", type=int, required=True)
    parser.add_argument("--attempts", type=int, default=50, choices=range(2, 51))
    args = parser.parse_args()

    deadline = time.monotonic() + args.seconds
    folder = args.output
    folder.mkdir(mode=0o700)
    cases = json.loads(CASES.read_text())

    print("Fingerprinting both snapshots", flush=True)
    settings = dict(
        base_sha256=fingerprint(args.base), judge_sha256=fingerprint(args.judge),
        cases=cases, facts=FACTS, listeners=LISTENERS, rubric=RULES, hypothesis=HYPOTHESIS,
        limit=LIMIT, batch_size=8, do_sample=False, reasoning_effort="none", suffix=DIRECT,
        attempts_per_arm=args.attempts, seconds=args.seconds, alternatives=edit_scope(),
        fixed=fixed_sweep()[:args.attempts], optimizer="gepa 0.1.4", seed=42,
    )

    tokenizer = AutoTokenizer.from_pretrained(args.base, local_files_only=True)
    model = WeightModel(load_model(args.base), tokenizer)
    judge = LocalJudge(args.judge)
    comparison = Comparison(model, judge, cases)

    print("Generating fresh baseline", flush=True)
    original = comparison.generate()
    baseline = comparison.assess(original)
    _save(folder / "baseline.json", baseline)

    cap = (deadline - time.monotonic() - 90) / 2
    _save(folder / "settings.json", dict(settings, seconds_per_arm=cap))
    print(f'Baseline {baseline["score"]:.4f}, seconds per arm {cap:.1f}', flush=True)
    if cap < 120:
        raise RuntimeError("Not enough time for a comparison")

    search = Search(comparison, folder, cap, baseline, args.attempts)
    search.run()
    if comparison.generate() != original:
        raise RuntimeError("Baseline token replay failed")
    summary = dict(
        completed_per_arm=len(search.completed), elapsed_by_arm=search.spent,
        peak_gpu_bytes=torch.cuda.max_memory_allocated(), baseline_replayed=True,
        judge_decisions=judge.calls, exported=False, selected=False,
        review="Awaiting speaker review",
    )
    _save(folder / "summary.json", summary)
    print(f"Replayed the original replies after {len(search.completed)} attempts per method.")


if __name__ == "__main__":
    main()

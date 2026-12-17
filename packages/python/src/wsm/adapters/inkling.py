"""Public Inkling comparison and reversible live editing adapter."""

import json
from pathlib import Path

import torch
from transformers import AutoTokenizer

from ..comparison import EditSession, Region
from ..editing import WeightModel
from ..history import identities
from .judge import LocalJudge, score


CASES = Path(__file__).with_name("javanese-public.json")
LAYERS = (12, 8, 16, 20, 22)
WEIGHT = "model.language_model.layers.12.self_attn.o_proj.linear.weight"
DIRECT = "<|message_model|><|content_text|>"
LIMIT = 96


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
        if self.judge is None:
            missing = [dict(meaning=None, natural=None, register=None, reasons=[]) for _ in replies]
            return dict(tokens=tokens, replies=replies, grades=missing,
                        truncated=[row[-1] != self.stop for row in tokens])
        grades = self.judge.grade(self.cases, replies)
        return dict(tokens=tokens, replies=replies, grades=grades, **score(grades),
                    truncated=[row[-1] != self.stop for row in tokens])


def capture_activity(model, activity):
    """Measure the last prompt position on the public arrival and meal pairs."""
    hooks = []

    def observe(name):
        def hook(module, inputs, outputs):
            if outputs.shape[1] == 1:
                return
            last = outputs[4:8, -1].float().reshape(2, 2, -1, 8)
            distances = (last[:, 0] - last[:, 1]).abs().mean((0, 2))
            for i, value in enumerate(distances.tolist()):
                region = Region(name, i * 8, i * 8 + 8)
                activity[region] = activity.get(region, 0) + value
        return hook

    for layer in LAYERS:
        name = WEIGHT.replace(".12.", f".{layer}.")
        module = model.get_submodule(name.removesuffix(".weight"))
        hooks.append(module.register_forward_hook(observe(name)))
    return hooks


def load(args):
    from .packed import load_model
    from ..inspection.tracing import Tracer, capture_for, sites

    cases = json.loads(CASES.read_text())
    identity, legacy = identities(args, CASES)
    tokenizer = AutoTokenizer.from_pretrained(args.base, local_files_only=True)
    handle = WeightModel(load_model(args.base), tokenizer)
    comparison = Comparison(handle, None, cases)
    activity = {}
    memory = args.capture_mib * 1024**2
    capture = capture_for(comparison, args.capture, memory)
    print("Capture", args.capture, "effective", capture.mode,
          "up to", capture.size, "bytes", capture.reason)
    hooks = capture_activity(handle.model, activity)
    try:
        with capture.watch(handle.model, sites(handle.model)):
            initial = comparison.generate()
    finally:
        for hook in hooks:
            hook.remove()

    tracer = Tracer(comparison, initial, identity, capture, memory, args.trace_passes)
    return comparison, initial, tracer, activity, legacy


def start(args, loaded):
    comparison, initial, tracer, activity, legacy = loaded
    if args.judge:
        comparison.judge = LocalJudge(args.judge)
    first = [initial]

    def evaluate():
        tokens = first.pop() if first else comparison.generate()
        result = comparison.assess(tokens)
        if comparison.judge is None:
            return dict(completed=result["truncated"].count(False), details=result)
        return dict(krama=result["krama"], ngoko=result["ngoko"], meaning=result["meaning"],
                    overall=result["score"], details=result)

    regions = sorted(activity, key=activity.get, reverse=True)
    approved = regions[:args.regions]
    session = EditSession(
        comparison.model, evaluate, approved, identity=tracer.identity, history=args.history,
        legacy_identity=legacy,
        storage_bytes=args.storage_mib * 1024**2,
        checkpoint_every=getattr(args, "checkpoint_every", None),
        checkpoint_ms=getattr(args, "checkpoint_ms", None),
        attempts=args.attempts, target="krama" if args.judge else "completed",
        activity={r: activity[r] for r in approved},
        hypothesis="Hypothesis: listener cues may affect other layers. Compare the failed "
                   "teacher and grandparent cases in a different layer. Look for a Krama gain "
                   "with no drop in Ngoko or meaning.",
    )
    session.allow_output("lm_head.weight")
    return session

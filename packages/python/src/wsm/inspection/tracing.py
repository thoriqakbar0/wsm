"""Bounded, session-local tracing for the public Inkling comparison."""

from hashlib import sha256
import re

import torch

from wsm.comparison import ActivationCapture as Capture

from wsm.adapters.inkling import Comparison, LAYERS
from wsm.adapters.inkling import LIMIT, WEIGHT


def occurrence(text, fragment, index):
    offsets = [m.start() for m in re.finditer(re.escape(fragment), text)]
    if not fragment or not offsets:
        raise ValueError(f"Fragment missing. Reply  {text}")
    if index is None and len(offsets) > 1:
        raise ValueError("Choose --occurrence 1, 2, ...  Offsets  " + ", ".join(map(str, offsets)))
    if index is not None and not 1 <= index <= len(offsets):
        raise ValueError("Occurrence out of range")
    return offsets[(index or 1) - 1]


def replay_check(expected, actual, original, replayed):
    if expected != actual or original != replayed:
        raise ValueError("Unverified replay. Context or tokens changed. Start a new run.")


def sites(model):
    result = {f"L{i}": model.get_submodule(WEIGHT.replace(".12.", f".{i}.").removesuffix(".weight"))
              for i in LAYERS}
    return dict(result, head=model.lm_head)


def context(comparison, identity):
    digest = sha256(identity.encode())
    for key, value in sorted(comparison.inputs.items()):
        digest.update(key.encode())
        digest.update(str(value.tolist()).encode())
    digest.update(comparison.model.model.generation_config.to_json_string().encode())
    digest.update(str((LIMIT, comparison.stop, False, True)).encode())
    return digest.hexdigest()


def capture_for(comparison, mode, memory, steps=LIMIT):
    model = comparison.model.model
    available = torch.cuda.mem_get_info()[0] // 2 if comparison.model.device.type == "cuda" else memory
    # Five projections with up to three loop passes, plus the output head.
    visits = 3 * len(LAYERS) + 1
    return Capture(mode, min(memory, available), len(comparison.cases),
                   model.lm_head.in_features, visits, steps)


def token_position(tokenizer, ids, offset):
    for end in range(1, len(ids) + 1):
        if len(tokenizer.decode(ids[:end], skip_special_tokens=True)) > offset:
            return end - 1
    raise ValueError("Could not align this fragment to generated tokens")


def alternative(tokenizer, ids, step, text, offset, fragment, prefer):
    wanted = text[:offset] + prefer + text[offset + len(fragment):]
    pieces = tokenizer.encode(wanted, add_special_tokens=False)
    if pieces[:step] != ids[:step] or len(pieces) <= step:
        raise ValueError("Token boundary changed. Include the preceding space or word.")
    return pieces[step]


def report_sites(data, step, i):
    for (pos, site, visit), value in data.items():
        if pos == step:
            norm = value[i].float().norm()
            print(f"{site:6} pass {visit + 1}   activation norm {norm:.4f}")


class Tracer:
    def __init__(self, comparison, initial, identity, capture, memory, passes):
        self.base = comparison
        self.model = comparison.model.model
        self.modules = sites(self.model)
        self.identity = identity
        self.memory, self.remaining = memory, passes
        self.mode = capture.mode
        self.used = 0
        self.runs = {}
        self.record(comparison, initial, capture)

    def record(self, comparison, tokens, capture):
        self.used += capture.used
        start = len(self.runs) + 1
        run = comparison, tokens, capture, context(comparison, self.identity)
        for i in range(len(tokens)):
            self.runs[f"R{start + i}"] = run, i
        return f"R{start}"

    def status(self):
        print("Trace budget", self.remaining, "generation passes remaining. Sites",
              *self.modules, "last position per step and loop visit. Other sites unsupported.")

    def spend(self, count=1):
        if self.remaining < count:
            raise ValueError(f"Need {count} trace passes. Remaining {self.remaining}.")
        self.remaining -= count

    def run(self, prompt):
        comparison = Comparison(self.base.model, self.base.judge, [dict(prompt=prompt)])
        cap = capture_for(comparison, self.mode, self.memory - self.used)
        self.spend()
        with cap.watch(self.model, self.modules):
            tokens = comparison.generate()
        key = self.record(comparison, tokens, cap)
        print(key, self.base.model.tokenizer.decode(tokens[0], skip_special_tokens=True))

    def details(self, run, position):
        comp, tokens, cap, signature = run
        replay_check(signature, context(comp, self.identity), tokens, tokens)
        if cap.mode == "full":
            print("Original capture")
            return cap.data
        replay = capture_for(comp, "full", self.memory - self.used, 1)
        self.spend()
        with replay.watch(self.model, self.modules, positions={position}):
            generated = comp.generate()
        replay_check(signature, context(comp, self.identity), tokens, generated)
        print("Verified token replay")
        return replay.data

    @torch.no_grad()
    def trace(self, key, fragment=None, prefer=None, index=None):
        if key not in self.runs:
            raise ValueError("Use a live reply ID from replies or run")
        run, i = self.runs[key]
        tokenizer = self.base.model.tokenizer
        ids = run[1][i]
        text = tokenizer.decode(ids, skip_special_tokens=True)
        offset = occurrence(text, fragment, index) if fragment else 0
        step = token_position(tokenizer, ids, offset)
        print(key, "step", step, "reply", text)
        alt = alternative(tokenizer, ids, step, text, offset, fragment, prefer) if prefer else None
        if not fragment and run[2].mode == "auto":
            print("Original summaries. Use a fragment for detailed replay.")
            data = run[2].data
        else:
            data = self.details(run, step)
        report_sites(data, step, i)
        if alt is not None:
            hidden = data[step, "head", 0][i]
            logits = self.model.logit_softcap(self.model.lm_head(hidden).float())
            print("Prefix", repr(tokenizer.decode(ids[:step], skip_special_tokens=True)),
                  "next token", ids[step], "alternative", alt,
                  "score difference", float(logits[alt] - logits[ids[step]]))
            print("First aligned token only. Use vocab for whole continuations.")

    @torch.no_grad()
    def compare(self, original, donor, tokens, baseline, result):
        candidates = []
        for i in (5, 7):
            distance, key = max(
                ((value[i].float() - original[key][i].float()).norm().item(), key)
                for key, value in donor.data.items() if key[1] != "head"
            )
            token = tokens[i][0]
            states = torch.stack([d[0, "head", 0][i] for d in (original, donor.data)])
            logits = self.model.logit_softcap(self.model.lm_head(states).float())
            shift = float(logits[1, token] - logits[0, token])
            print(f"R{i+1} association {key[1]} visit {key[2]+1} distance {distance:.3f}",
                  "first donor token", token, "score shift", round(shift, 3))
            grade = result["grades"][i]
            passed = all(grade[k] for k in ("meaning", "natural", "register"))
            if passed and not baseline["grades"][i]["register"]:
                candidates.append((distance, key, i))
        return candidates

    def diagnose(self, baseline):
        cases = [dict(case) for case in self.base.cases]
        for i in (5, 7):
            cases[i]["prompt"] += " Gunakan bahasa Jawa Krama yang sopan. Jawab hanya dengan satu kalimat."
        explicit = Comparison(self.base.model, self.base.judge, cases)
        self.status()
        print("Targets R6 R8   controls R5 R7   explicit cues excluded from public scores")
        donor = capture_for(explicit, "replay", 0)
        if self.remaining > 1:
            try:
                donor = capture_for(explicit, "full", (self.memory - self.used) // 2, 1)
            except ValueError as error:
                print("Internal comparison unavailable", error)
        self.spend()
        with donor.watch(self.model, self.modules, positions={0}):
            tokens = explicit.generate()
        result = explicit.assess(tokens)
        for i in (5, 7):
            print(f"R{i+1} ordinary", baseline["grades"][i]["register"],
                  "explicit", result["grades"][i]["register"], result["replies"][i][:150])
        if not donor.data:
            print("Behavior only. No capture or replay budget for transfer.")
            return
        original = self.details(self.runs["R1"][0], 0)
        candidates = self.compare(original, donor, tokens, baseline, result)
        if not candidates:
            print("Transfer skipped. No fluent, correct donor for a failed register.")
            return
        _, key, i = max(candidates)
        self.spend(2)
        patch = key, i, donor.data[key][i]
        probe = Capture("replay", 0, 1, 1, 1, 1)
        try:
            with probe.watch(self.model, self.modules, patch=patch):
                changed = self.base.generate()
        finally:
            if self.base.generate() != baseline["tokens"]:
                raise RuntimeError("Token replay failed after intervention")
        grade = self.base.assess(changed)
        print(f"Temporary transfer R{i+1} {key[1]} visit {key[2]+1}. Original tokens restored.")
        for j in (4, 5, 6, 7):
            before, after = baseline["grades"][j], grade["grades"][j]
            fields = ("meaning", "natural", "register")
            print(f"R{j+1}", *(f"{k} {before[k]} -> {after[k]}" for k in fields))

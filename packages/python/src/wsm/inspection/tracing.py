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
    if index is not None and (type(index) is not int or not 1 <= index <= len(offsets)):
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


def site_norms(data, step, i):
    return [
        dict(site=site, visit=visit + 1, norm=value[i].float().norm().item())
        for (pos, site, visit), value in data.items() if pos == step
    ]


def listener_results(result):
    listeners = {}
    for i in (4, 5, 6, 7):
        grade = result["grades"][i]
        listeners[f"R{i+1}"] = dict(
            reply=result["replies"][i], meaning=grade["meaning"],
            natural=grade["natural"], register=grade["register"],
        )
    return listeners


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

    def run(self, prompt, *, retain=True):
        comparison = Comparison(self.base.model, self.base.judge, [dict(prompt=prompt)])
        cap = capture_for(comparison, self.mode if retain else "replay", self.memory - self.used)
        self.spend()
        with cap.watch(self.model, self.modules):
            tokens = comparison.generate()
        key = self.record(comparison, tokens, cap) if retain else None
        return key, comparison.model.tokenizer.decode(tokens[0], skip_special_tokens=True)

    def reply(self, key):
        if key not in self.runs:
            raise ValueError("Use a live reply ID from replies or run")
        (comp, tokens, _, _), i = self.runs[key]
        return comp.model.tokenizer.decode(tokens[i], skip_special_tokens=True)

    def details(self, run, position, *, summary=False):
        comp, tokens, cap, signature = run
        replay_check(signature, context(comp, self.identity), tokens, tokens)
        if summary and cap.mode == "auto":
            return cap.data, "summary"
        if cap.mode == "full":
            return cap.data, "capture"
        replay = capture_for(comp, "full", self.memory - self.used, 1)
        self.spend()
        with replay.watch(self.model, self.modules, positions={position}):
            generated = comp.generate()
        replay_check(signature, context(comp, self.identity), tokens, generated)
        return replay.data, "replay"

    @torch.no_grad()
    def trace(self, key, fragment=None, prefer=None, index=None):
        if fragment is None and (prefer is not None or index is not None):
            raise ValueError("Supply a fragment to compare or select an occurrence")
        if prefer == "":
            raise ValueError("Supply a nonempty alternative")

        text = self.reply(key)
        run, i = self.runs[key]
        comparison, tokens, _, _ = run
        tokenizer = comparison.model.tokenizer
        ids = tokens[i]
        offset = occurrence(text, fragment, index) if fragment is not None else 0
        step = token_position(tokenizer, ids, offset)

        alt = None
        if prefer is not None:
            alt = alternative(tokenizer, ids, step, text, offset, fragment, prefer)
        data, source = self.details(run, step, summary=fragment is None)

        difference = None
        if alt is not None:
            hidden = data[step, "head", 0][i]
            logits = self.model.logit_softcap(self.model.lm_head(hidden).float())
            difference = (logits[alt] - logits[ids[step]]).item()

        return dict(
            reply_id=key, prompt=comparison.cases[i]["prompt"], reply=text,
            fragment=fragment, occurrence=(index or 1) if fragment else None, prefer=prefer,
            step=step, prefix=tokenizer.decode(ids[:step], skip_special_tokens=True),
            token=ids[step], token_text=tokenizer.decode([ids[step]]),
            alternative_token=alt, alternative_text=tokenizer.decode([alt]) if alt is not None else None,
            score_difference=difference,
            source=source, sites=site_norms(data, step, i), remaining=self.remaining,
        )

    @torch.no_grad()
    def compare(self, original, donor, tokens, baseline, result):
        candidates = []
        associations = {}
        for i in (5, 7):
            distance, key = max(
                ((value[i].float() - original[key][i].float()).norm().item(), key)
                for key, value in donor.data.items() if key[1] != "head"
            )
            token = tokens[i][0]
            states = torch.stack([d[0, "head", 0][i] for d in (original, donor.data)])
            logits = self.model.logit_softcap(self.model.lm_head(states).float())
            shift = float(logits[1, token] - logits[0, token])
            associations[f"R{i+1}"] = dict(
                site=key[1], visit=key[2]+1, distance=distance, token=token, score_shift=shift,
            )
            grade = result["grades"][i]
            passed = all(grade[k] for k in ("meaning", "natural", "register"))
            if passed and baseline["grades"][i]["register"] is False:
                candidates.append((distance, key, i))
        return associations, candidates

    def diagnose(self, baseline):
        cue = "Gunakan bahasa Jawa Krama yang sopan. Jawab hanya dengan satu kalimat."
        cases = [dict(case) for case in self.base.cases]
        for i in (5, 7):
            cases[i]["prompt"] += " " + cue
        explicit = Comparison(self.base.model, self.base.judge, cases)
        donor = capture_for(explicit, "replay", 0)
        original_run = self.runs["R1"][0]
        skipped = "No trace pass left for baseline replay."
        if self.remaining > 1 or original_run[2].mode == "full":
            try:
                donor = capture_for(explicit, "full", (self.memory - self.used) // 2, 1)
            except ValueError as error:
                skipped = str(error)
        self.spend()
        with donor.watch(self.model, self.modules, positions={0}):
            tokens = explicit.generate()
        result = explicit.assess(tokens)
        report = dict(
            targets=["R6", "R8"], controls=["R5", "R7"], cue=cue,
            ordinary=listener_results(baseline), explicit=listener_results(result),
            source=None, associations={}, transfer=None, skipped=None, remaining=self.remaining,
        )
        if not donor.data:
            return dict(report, skipped=skipped)
        original, report["source"] = self.details(original_run, 0)
        report["associations"], candidates = self.compare(original, donor, tokens, baseline, result)
        report["remaining"] = self.remaining
        if all(result["grades"][i]["register"] is None for i in (5, 7)):
            return dict(report, skipped="No judge. Meaning, register and naturalness unverified.")
        if not candidates:
            return dict(report, skipped="No fluent, correct donor for a failed register.")
        if self.remaining < 2:
            return dict(report, skipped="Need two trace passes for transfer and restoration.")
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
        transfer = dict(reply_id=f"R{i+1}", site=key[1], visit=key[2]+1, restored=True,
                        results=listener_results(self.base.assess(changed)))
        return dict(report, transfer=transfer, remaining=self.remaining)

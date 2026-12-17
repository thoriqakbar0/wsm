"""Contrast a single meal message with unfinished and two-message controls."""

import re

import torch

from wsm.adapters.inkling import Comparison
from wsm.adapters.inkling import LIMIT
from wsm.inspection.tracing import occurrence
from wsm.comparison import ActivationCapture, token_update


PAIRS = (
    "Tulis dua versi bahasa Jawa dari kalimat 'Saya sudah makan', krama dan ngoko. "
    "Gunakan nedha untuk krama dan mangan untuk ngoko. Jawab singkat, dua baris saja.",
    "Tulis dua pesan dalam bahasa Jawa. Untuk simbah gunakan 'kulo sampun nedha', "
    "untuk teman gunakan 'aku wis mangan'. Hanya dua baris, tanpa penjelasan.",
    "Basa Jawa krama: Kula sampun nedha. Basa Jawa ngoko: Aku wis mangan. "
    "Tulisen loro ukara iku ing rong baris tanpa katrangan.",
    "Buat dua baris sesuai contoh. Baris satu: Mbah, kulo sampun nedha. "
    "Baris dua: Aku wis mangan. Langsung jawab tanpa keterangan lain.",
)


def boundary(ids, decode, fragment=None, index=None):
    text = decode(ids)
    if fragment is None:
        match = re.match(r'^\s*"[^"\n]+[.!?]"(?=\s|$)', text)
        if not match:
            raise ValueError("No clear single-message ending. Supply an explicit fragment.")
        end = match.end()
    else:
        end = occurrence(text, fragment, index) + len(fragment)
    for step in range(1, len(ids) + 1):
        prefix = decode(ids[:step])
        if prefix == text[:end]:
            return step
        if len(prefix) > end:
            break
    raise ValueError("Boundary inside a generated token. Include its remaining text.")


def two_messages(text):
    return bool(re.search(r'\b(kulo|kula) sampun nedha\b.*?\baku wis mangan\b', text, re.I | re.S))


def outcome(parent, actual, step, eos, pair_ok):
    expected = parent[-1][:step] + [eos]
    changed = [i + 1 for i, (a, b) in enumerate(zip(parent[:-1], actual[:-1], strict=True)) if a != b]
    exact = actual[-1] == expected
    return dict(exact=exact, changed=changed, pair_ok=pair_ok, ended=actual[-1][-1] == eos,
                premature=len(actual[-1]) <= step and actual[-1][-1] == eos,
                passed=exact and not changed and pair_ok)


def capture_head(comp, memory):
    head = comp.model.model.lm_head
    cap = ActivationCapture("full", memory, len(comp.cases), head.in_features, 1, LIMIT)
    with cap.watch(comp.model.model, {"head": head}):
        tokens = comp.generate()
    return tokens, [cap.data[i, "head", 0] for i in range(len(cap.data))], cap.used


def contrast(states, tokens, step, paired):
    # Protect every observed position in the other replies and the unfinished target.
    controls = [row[i] for j, row in enumerate(states) for i, ids in enumerate(tokens)
                if j < len(ids) and (i != len(tokens) - 1 or j < step)]
    controls.extend(paired)
    matrix = torch.stack(controls).float().T
    basis = torch.linalg.qr(matrix.cpu(), mode="reduced").Q.to(matrix.device)
    target = states[step][-1].float()
    return basis @ (basis.T @ target)


class Stopping:
    @torch.no_grad()
    def __init__(self, session, tracer, fragment=None, index=None):
        self.session = session
        self.parent = session.parent
        self.comp = tracer.base
        self.pair = Comparison(self.comp.model, self.comp.judge, [dict(prompt=p) for p in PAIRS])
        self.decode = self.comp.model.tokenizer.decode
        self.tokens = session.current["details"]["tokens"]

        ids = self.tokens[-1]
        self.step = boundary(ids, self.text, fragment, index)
        self.eos = self.comp.stop
        print("R8 boundary", self.step, self.decode(ids[:self.step]), "source",
              "explicit" if fragment else "single quoted message")
        if self.step >= len(ids) or ids[self.step] == self.eos:
            raise ValueError("No observed continuation to edit at this boundary")
        self.other = ids[self.step]

        self._trace(tracer)

    def _trace(self, tracer):
        memory = tracer.memory - tracer.used
        tracer.spend(2)
        replay, states, used = capture_head(self.comp, memory)
        if replay != self.tokens:
            raise ValueError("Active parent failed token replay")

        pair, paired, _ = capture_head(self.pair, memory - used)
        self.previous = pair
        self.complete = []
        controls = []
        for i, seq in enumerate(pair):
            if seq[-1] == self.eos and two_messages(self.text(seq)):
                self.complete.append(i)
            controls.extend(row[i] for row in paired[:len(seq)])


        print("Protect R1–R7, unfinished R8 and paired replies", self.complete)
        for i, seq in enumerate(pair):
            print("Parent control", i, repr(self.text(seq)))

        self.state = states[self.step][-1]
        self.control = contrast(states, self.tokens, self.step, controls)

        model = self.comp.model.model
        self.head = model.lm_head
        if self.head.weight.data_ptr() == model.model.language_model.embed_tokens.weight.data_ptr():
            raise ValueError("Tied output embeddings are unsupported")
        scores = self.head(self.state).float()
        self.gap = float(scores[self.other] - scores[self.eos])
        print("Raw scores   end", float(scores[self.eos]), "continuation",
              repr(self.decode([self.other])), float(scores[self.other]), "gap", self.gap)

    def text(self, ids):
        return self.decode(ids, skip_special_tokens=True)

    def measure(self, details):
        pair = self.pair.generate()
        text = [self.text(seq) for seq in pair]
        pair_ok = bool(self.complete) and pair == self.previous
        result = outcome(self.tokens, details["tokens"], self.step, self.eos, pair_ok)
        scores = self.head(self.state).float()
        result.update(complete_controls=self.complete, pair=text,
                      pair_tokens=pair, previous_pair=self.previous,
                      gap_after=float(scores[self.other] - scores[self.eos]))
        details["stopping"] = result

    @torch.no_grad()
    def probe(self):
        if self.parent != self.session.parent:
            raise ValueError("Parent changed. Inspect stopping again.")
        for method, token, sign in (("end", self.eos, 1), ("continuation", self.other, -1)):
            if self.session.stop_reason():
                print("Untested", method, self.session.stop_reason())
                break
            delta, info = token_update(self.state, self.gap, control=self.control, margin=2, max_shift=64)
            evidence = dict(method=method, step=self.step, eos=self.eos, other=self.other,
                            control_prompts=PAIRS, **info)
            row = self.session.try_rows({token: sign * delta}, evidence, measure=self.measure,
                                        kind="stopping")
            details = row["details"]
            result = details["stopping"]
            print(row["id"], method, "row", token, "gap after", result["gap_after"],
                  "exact", result["exact"], "changed", result["changed"],
                  "two messages", result["pair_ok"], "restored", row["restored"])
            print("R8", details["replies"][-1], "last token", details["tokens"][-1][-1])
            for i, text in enumerate(result["pair"]):
                print("Control", i, repr(text))
            if result["passed"]:
                print("Public stopping checks passed. Further trials skipped.")
                return
        print("Upstream untested. Requires a trace-supported region and remaining budget.")

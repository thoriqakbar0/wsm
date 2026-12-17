"""Contextual vocabulary trials against the eight public Inkling replies."""

from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
import json
import re

import torch

from wsm.comparison import plateau_evidence, token_update

DICTIONARY = Path(__file__).resolve().parents[1] / "examples/benchmark/javanese-vocab.tsv"


def words(text):
    return re.findall(r"\w+", text.lower())


def discover(cases):
    pairs = defaultdict(list)
    for friend in (4, 6):
        left, right = (words(cases[i]["target"]) for i in (friend, friend + 1))
        # Only propose one-to-one aligned words. Skip ambiguous middle spans.
        if len(left) != len(right):
            left, right = left[:2], right[:2]
        for old, new in zip(left, right):
            if old != new and (friend, friend + 1) not in pairs[old, new]:
                pairs[old, new].append((friend, friend + 1))
    return pairs


def resolve(old, new, scope, proposals):
    if scope == "global":
        return list(range(8)), []
    if scope in ("auto", "krama"):
        pairs = proposals.get((old, new))
        if (old, new) == ("simbah", "mbah"):
            pairs = [(6, 7)]
        if new == "kulo" and old in {"kula", "aku"}:
            # The requested spelling shares the public first-person listener contrasts.
            pairs = proposals.get(("aku", "kula"))
        if not pairs:
            raise ValueError("No clear pair. Specify --when R8/R7 (target/control) or --global.")
        return [i for _, i in pairs], [j for j, _ in pairs]
    if not re.fullmatch(r"R[1-8](,R[1-8])*/R[1-8](,R[1-8])*", scope):
        raise ValueError("Use --when R6,R8/R5,R7 or --global")
    targets, controls = [[int(s[1:])-1 for s in side.split(",")] for side in scope.split("/")]
    if len(set(targets + controls)) != len(targets + controls) or len(targets) != len(controls):
        raise ValueError("Each target needs a distinct paired control")
    return targets, controls


def replace_word(text, old, new):
    match = re.search(r"\s*(?<!\w)(" + re.escape(old) + r")(?!\w)", text, re.I)
    if match is None:
        return None
    start = match.start(1)
    word = new.capitalize() if text[start].isupper() else new
    return text[:match.start()], match.group(), text[match.start():start] + word


@dataclass
class Mapping:
    old: str
    new: str
    scope: str
    targets: list
    controls: list
    origin: str

    @property
    def key(self):
        return f"{self.old}@{case_ids(self.targets)}"

    @property
    def label(self):
        return f"{self.old} → {self.new}"


def read_dictionary(path):
    entries = []
    for i, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip() or line.startswith("#"):
            continue
        parts = line.split("\t")
        if len(parts) not in (2, 3):
            raise ValueError(f"Line {i} needs source, target and optional scope separated by tabs")
        entries.append((*parts[:2], parts[2] if len(parts) == 3 else "auto", "dictionary"))
    return entries


def case_ids(indices):
    return ",".join(f"R{i+1}" for i in indices) or "none"


def contains(reply, word):
    return word.lower() in words(reply)


def protected(base, result):
    failed = set()
    for i, (before, after) in enumerate(zip(base["grades"], result["grades"], strict=True)):
        if any(before[k] and not after[k] for k in ("meaning", "natural", "register")):
            failed.add(i)
        if looping(result["replies"][i]) and not looping(base["replies"][i]):
            failed.add(i)
    return sorted(failed)


def looping(reply):
    return bool(re.search(r"\b(\w+)(?:\s+\1){2,}\b", reply, re.I))


def main_reply(text):
    return text.strip().splitlines()[0] if text.strip() else ""


def rewrite_prefix(prefix, entries, case):
    for item in entries:
        if case in item.targets:
            pattern = r"\b" + re.escape(item.old) + r"\b"
            def substitute(match):
                return item.new.capitalize() if match[0][0].isupper() else item.new
            prefix = re.sub(pattern, substitute, prefix, flags=re.I)
    return prefix


class Continuation:
    """Hidden states for a fixed continuation. Only the untied LM head may change."""

    @torch.no_grad()
    def __init__(self, comp, i, prefix, word):
        model, tokenizer = comp.model.model, comp.model.tokenizer
        prompt = comp.inputs.input_ids[i][comp.inputs.attention_mask[i].bool()].tolist()
        def encode(text):
            return tokenizer.encode(text, add_special_tokens=False)

        before, full = encode(prefix), encode(prefix + word)
        if full[:len(before)] != before or len(full) == len(before):
            raise ValueError("Word boundary crosses tokens. Choose another public example.")
        self.ids = full[len(before):]
        self.prefix = prefix
        self.head = model.lm_head
        self.softcap = model.logit_softcap
        self.states = self._states(comp, prompt + full[:-1])
        self.original = self.score()

    def _states(self, comp, ids):
        model = comp.model.model
        states = []

        def save_input(_, args):
            states.append(args[0][0].detach().clone())

        inputs = torch.tensor([ids], device=comp.model.device)
        hook = self.head.register_forward_pre_hook(save_input)
        try:
            model(input_ids=inputs, attention_mask=torch.ones_like(inputs), use_cache=False,
                  logits_to_keep=len(self.ids))
        finally:
            hook.remove()
        hidden, = states
        if len(hidden) != len(self.ids):
            raise ValueError("Could not align continuation states")
        return hidden

    @torch.no_grad()
    def score(self):
        scores = self.softcap(self.head(self.states).float()).log_softmax(-1)
        return sum(float(scores[i, token]) for i, token in enumerate(self.ids))

    @torch.no_grad()
    def plan(self, control, factor, basis):
        logits = self.head(self.states).float()
        changes, evidence = {}, []
        for j, token in enumerate(self.ids):
            target = logits[j, token].item()
            logits[j, token] = -torch.inf
            gap = float(logits[j].max()) - target
            other = None if control is None else control.states[j]
            if other is not None and basis is not None:
                other = projection(self.states[j], other, basis)
            if gap < -1:
                info = dict(token=token, gap=gap, strength=0, shift=0, prior=self.ids[:j])
                evidence.append(dict(info, prefix=self.prefix, direction="already preferred"))
                continue
            delta, info = token_update(self.states[j], gap, control=other, factor=factor, max_shift=32)
            changes[token] = changes.get(token, 0) + delta
            evidence.append(dict(info, token=token, prefix=self.prefix, prior=self.ids[:j]))
        return changes, evidence


class Example:
    def __init__(self, comp, baseline, mapping, i, control, prior=()):
        self.index, self.mapping = i, mapping
        parts = replace_word(baseline["replies"][i], mapping.old, mapping.new)
        if not parts and (mapping.old, mapping.new) == ("kula", "kulo"):
            # Compare both spellings at the actual pronoun position, even when the
            # original response used Ngoko. Retain the real reply for evaluation.
            parts = replace_word(baseline["replies"][i], "aku", mapping.new)
            if parts:
                prefix, _, preferred = parts
                parts = prefix, preferred[:-1] + "a", preferred
                print(f"R{i+1} comparing both spellings at the original aku position")
        if not parts:
            parts = replace_word(comp.cases[i]["target"], mapping.old, mapping.new)
        if not parts:
            raise ValueError(f"R{i+1} lacks {mapping.old}. Inspect replies and narrow the scope.")
        prefix, old, new = parts
        prefix = rewrite_prefix(prefix, prior, i)
        self.before = Continuation(comp, i, prefix, old)
        self.after = Continuation(comp, i, prefix, new)
        self.control = None
        if control is not None:
            # Hold the answer prefix fixed and vary the listener in the prompt.
            self.control = Continuation(comp, control, prefix, new)
        if self.before.ids == self.after.ids:
            raise ValueError("Mapping has identical token sequences")

    def measure(self, result):
        before = self.after.original - self.before.original
        after = self.after.score() - self.before.score()
        reply = main_reply(result["replies"][self.index])
        return dict(case=self.index + 1, mapping=self.mapping.label, original=before, margin=after,
                    gain=after-before, generated=contains(reply, self.mapping.new))


def projection(state, control, basis):
    """Project onto the span of observed control states and the paired listener."""
    state = state.float()
    residual = control.float() - basis @ (basis.T @ control.float())
    projected = basis @ (basis.T @ state)
    norm = residual.dot(residual)
    if norm > 1e-6:
        projected += residual * (state.dot(residual) / norm)
    return projected


def control_basis(capture, examples, baseline):
    """Keep common unedited prefixes stable when full activation data is available."""
    if capture is None or capture.mode != "full":
        return None
    targets = {e.index for e in examples}
    rows = []
    for (step, name, _), states in capture.data.items():
        if name != "head" or step >= 24:
            continue
        for i, tokens in enumerate(baseline["tokens"]):
            if i not in targets and step < len(tokens):
                rows.append(states[i])
    if not rows:
        return None
    matrix = torch.stack(rows).float().T
    return torch.linalg.qr(matrix.cpu(), mode="reduced").Q.to(matrix.device)


def combine(examples, method, factor, basis=None):
    updates, steps = defaultdict(list), []
    for example in examples:
        direction = method if isinstance(method, str) else method[example.mapping.key]
        control = example.control if direction == "contrast" else None
        if direction == "contrast" and control is None:
            raise ValueError("Contrast unavailable without paired controls")
        local = basis
        if basis is not None and control is not None and len(examples) > 1:
            # Avoid pushing another edited word into this word's position.
            others = [e.after.states.float() for e in examples if e is not example]
            matrix = torch.cat([basis, torch.cat(others).T], dim=1)
            local = torch.linalg.qr(matrix.cpu(), mode="reduced").Q.to(matrix.device)
        changes, info = example.after.plan(control, factor, local)
        for token, vector in changes.items():
            updates[token].append(vector)
        steps.append(dict(case=example.index+1, tokens=info))
    return {k: torch.stack(v).mean(0) for k, v in updates.items()}, steps


def requested_scope(options):
    if not options:
        return "auto"
    if options == ["--global"]:
        return "global"
    if len(options) == 2 and options[0] == "--when" and options[1] != "global":
        return options[1]
    raise ValueError("Use --global or --when R8/R7")


def mappings(entries, proposals):
    if not entries:
        raise ValueError("Provide at least one mapping")
    result = []
    for old, new, scope, origin in entries:
        if not all(re.fullmatch(r"\w+", word) for word in (old, new)) or old.lower() == new.lower():
            raise ValueError("Use two distinct words")
        old, new = old.lower(), new.lower()
        targets, controls = resolve(old, new, scope, proposals)
        item = Mapping(old, new, scope, targets, controls, origin)
        for prior in result:
            if old.lower() == prior.old.lower() and set(targets).intersection(prior.targets):
                raise ValueError(f"Duplicate or conflicting entries  {prior.label}  {item.label}")
        result.append(item)
    return result


def observed(row, word):
    return any(w["mapping"] == word["mapping"] and w["case"] == word["case"] and w["generated"]
               for w in row["details"]["words"])


def method_name(method):
    if isinstance(method, dict):
        return " + ".join(f"{name} {value}" for name, value in method.items())
    return method


def summary(row):
    evidence = row["evidence"]
    print(row["id"], method_name(evidence["method"]), "factor", evidence["factor"],
          "Krama", row["metrics"]["krama"], "Ngoko", row["metrics"]["ngoko"],
          "Meaning", row["metrics"]["meaning"])
    for change in row["details"]["words"]:
        print(f'  R{change["case"]} {change["mapping"]}  log preference '
              f'{change["original"]:.3f} → {change["margin"]:.3f}  generated {change["generated"]}')
    print("Changed replies", case_ids(row["details"]["changed"]),
          "Regressions", case_ids(row["details"]["regressions"]), "Restored", row["restored"])


def quality(details, cases):
    for i in cases:
        grade = details["grades"][i]
        if not grade["meaning"] or not grade["natural"] or (i >= 3 and not grade["register"]):
            return False
    return True


def success(row):
    data = row["details"]
    targets = {item["case"] - 1 for item in data["words"]}
    clean = all(not looping(data["replies"][i]) for i in targets)
    complete = all(not data["truncated"][i] for i in targets)
    return (not data["regressions"] and complete and clean and quality(data, targets)
            and all(item["generated"] for item in data["words"]))


def merit(row):
    data = row["details"]
    count = sum(w["generated"] for w in data["words"])
    contrast = row["evidence"]["method"] == "contrast"
    targets = {w["case"] - 1 for w in data["words"]}
    collateral = set(data["changed"]) - targets
    return (success(row), -len(data["regressions"]), count, -len(collateral), contrast,
            min(w["gain"] for w in data["words"]))


def stalled(rows):
    recent = rows[-4:]
    regions = {i for row in recent for i in row["rows"]}
    factors = {row["evidence"]["factor"] for row in recent}
    values = [sum(w["generated"] for w in row["details"]["words"]) for row in recent]
    return plateau_evidence(values, regions, factors)


def show_scope(item):
    print(item.label, item.scope, item.origin,
          "targets", case_ids(item.targets), "controls", case_ids(item.controls))


def report_behavior(entry, details, displayed):
    for i in entry.targets + entry.controls:
        if i in displayed:
            continue
        displayed.add(i)
        grade = details["grades"][i]
        metrics = [f"{k} {grade[k]}" for k in ("meaning", "natural", "register")]
        print(f"R{i+1}", *metrics, "truncated", details["truncated"][i],
              main_reply(details["replies"][i])[:120])


def read_review(path, row):
    """Import a trusted independent evaluator's verdict for this exact attempt."""
    if not success(row):
        raise ValueError("Behavior checks must pass before review")
    fields = Path(path).read_text().strip().split("\t")
    if len(fields) != 4:
        raise ValueError("Expected attempt ID, reviewer, pass or fail, and reason")
    attempt, reviewer, verdict, reason = fields
    complete = reviewer.strip() and reason.strip() and verdict in ("pass", "fail")
    if attempt != row["id"] or not complete:
        raise ValueError("Wrong attempt or incomplete independent review")
    return dict(attempt=attempt, reviewer=reviewer, verdict=verdict, reason=reason)


class Vocabulary:
    def __init__(self, session, comp, capture=None):
        self.capture = capture
        self.session = session
        self.comp = comp
        self.baseline = session.baseline["details"]
        self.proposals = discover(comp.cases)
        self.dictionary = read_dictionary(DICTIONARY)
        self.entries = []
        self.examples = []
        self.results = []
        self.joint = []
        self.full = []
        self.agents = defaultdict(set)

    def inspect(self, word=None):
        found = False
        candidates = set(self.proposals) | set(self.agents)
        candidates.update((old, new) for old, new, _, _ in self.dictionary)
        candidates.update((e.old, e.new) for e in self.entries)
        scopes = {(x, y): scope for x, y, scope, _ in self.dictionary}
        for old, new in sorted(candidates):
            if word and old != word:
                continue
            found = True
            pairs = self.proposals.get((old, new), [])
            print(old, "→", new, "public pairs", len(pairs),
                  "confidence", "paired candidate" if pairs else "unverified")
            if (old, new) in scopes:
                print("  Dictionary preference", scopes[old, new])
            for i, j in pairs:
                print(f'  R{i+1} {self.comp.cases[i]["target"]}  R{j+1} {self.comp.cases[j]["target"]}')
            for i in sorted(self.agents[old, new]):
                print("  Agent inference from", f"R{i+1}", *self.baseline["grades"][i]["reasons"])
        for entry in self.entries:
            if not word or entry.old == word:
                show_scope(entry)
        if not found:
            raise ValueError("No matching entry. Use vocab discover krama or vocab prefer.")
        print("Inspect the meal dictionary with vocab verify or choose vocab prefer NEW over OLD.")

    def prepare(self, entries):
        self.entries, self.examples, self.results, self.full, self.joint = [], [], [], [], []
        items = mappings(entries, self.proposals)
        for item in items:
            if item.scope == "global":
                replies = self.baseline["replies"]
                item.targets = [i for i, text in enumerate(replies) if contains(text, item.old)]
            if not item.targets:
                raise ValueError(f"No public reply contains {item.old}")
            show_scope(item)
        self.entries = items
        print("Structural checks passed. Use vocab verify or vocab probe.")

    def build(self):
        if not self.entries:
            raise ValueError("Choose vocab prefer NEW over OLD or vocab apply FILE first")
        if self.examples:
            return
        model = self.comp.model.model
        if model.lm_head.weight.data_ptr() == model.model.language_model.embed_tokens.weight.data_ptr():
            raise ValueError("Tied output embeddings are unsupported")
        self.session.allow_output("lm_head.weight")
        self.examples = self.make_examples(())

    def make_examples(self, prior):
        examples = []
        for item in self.entries:
            for n, i in enumerate(item.targets):
                ctrl = item.controls[n] if item.controls else None
                example = Example(self.comp, self.baseline, item, i, ctrl, prior)
                print(f"R{i+1}", item.label, "tokens", example.before.ids, "→", example.after.ids)
                examples.append(example)
        return examples

    def attempt(self, examples, method, factor):
        reason = self.session.stop_reason()
        if reason:
            raise ValueError(f"Stopped for {reason}. Remaining preferences untested.")
        if not 0 < factor <= 4:
            raise ValueError("Use a positive factor up to 4")
        basis = None
        if method != "context":
            basis = control_basis(self.capture, examples, self.baseline)
        updates, steps = combine(examples, method, factor, basis)
        if not updates:
            raise ValueError("No actionable token gaps. Inspect the original replies.")
        controls = 0 if basis is None else basis.size(1)
        print("Extra protected prefix vectors", controls)
        evidence = dict(method=method, factor=factor, steps=steps, controls=controls,
                        mappings=[asdict(e) for e in self.entries if any(x.mapping == e for x in examples)])
        for item in steps:
            for token in item["tokens"]:
                print(f'R{item["case"]} row {token["token"]} gap {token["gap"]:.3f} '
                      f'strength {token["strength"]:.6g} shift {token["shift"]:.3f} cap 32')
        def measure(result):
            result["words"] = [e.measure(result) for e in examples]
            result["regressions"] = protected(self.baseline, result)
            tokens = zip(self.baseline["tokens"], result["tokens"], strict=True)
            result["changed"] = [i for i, (old, new) in enumerate(tokens) if old != new]
        row = self.session.try_rows(updates, evidence, measure=measure)
        self.results.append(row)
        if len(examples) == len(self.examples):
            self.full.append(row)
        summary(row)
        return row

    def compare_contrast(self, group, factor, rows):
        before = self.session.remaining
        try:
            rows.append(self.attempt(group, "contrast", factor))
        except ValueError as error:
            if before != self.session.remaining:
                raise
            print("Contrast unavailable", error)

    def probe(self, factor=1.0):
        if self.session.stop_reason():
            raise ValueError(f"No more attempts. Stopped for {self.session.stop_reason()}")
        self.build()
        self.results, self.full = [], []
        winners = []
        for entry in self.entries:
            if self.session.stop_reason():
                print("Untested", entry.label, "and remaining entries.", self.session.stop_reason())
                return
            group = [e for e in self.examples if e.mapping == entry]
            rows = [self.attempt(group, "context", factor)]
            if len(self.entries) == 1 and success(rows[0]):
                print("Public goal met. Review pending.")
                return
            if entry.controls and not self.session.stop_reason():
                self.compare_contrast(group, factor, rows)

            winners.append(max(rows, key=merit))

        if len(winners) > 1:
            if self.session.stop_reason():
                print("Composition untested.", self.session.stop_reason())
                return
            pairs = zip(self.entries, winners, strict=True)
            methods = {e.key: row["evidence"]["method"] for e, row in pairs}
            self.joint = self.make_examples(self.entries)
            self.attempt(self.joint, methods, factor)
        self.conflicts()

    def conflicts(self):
        if not self.full:
            print("Whole batch untested.")
            return
        best = max(self.full, key=merit)
        print("Best measured batch", best["id"])
        for word in best["details"]["words"]:
            matches = [r for r in self.results if r not in self.full and observed(r, word)]
            if not word["generated"]:
                print(word["mapping"], "lost in composition" if matches else "unresolved",
                      *(r["id"] for r in matches))
        print("Protected failures", case_ids(best["details"]["regressions"]))
        print(self.session.remaining, "attempts remaining. No selection. Independent review required.")

    def refine(self, count):
        if not self.full or count < 1:
            raise ValueError("Run vocab probe first and use a positive count")
        for _ in range(count):
            reason = self.session.stop_reason() or stalled(self.full)
            if reason:
                print("Refinement stopped", reason)
                break
            best = max(self.full, key=merit)
            if success(best):
                print("Requested words observed. Verify register and meaning.")
                break
            factor = best["evidence"]["factor"]
            shrink = bool(best["details"]["regressions"])
            tried = {r["evidence"]["factor"] for r in self.full}
            options = [factor * x for x in ((0.5, 0.75, 0.25) if shrink else (1.5, 2, 1.25))]
            choice = next((x for x in options if 0.125 <= x <= 4 and x not in tried), None)
            if choice is None:
                print("No untried strengths in range.")
                break
            self.attempt(self.joint or self.examples, best["evidence"]["method"], choice)
        self.conflicts()

    def verify(self, word=None):
        if not self.entries:
            entries = [e for e in self.dictionary if not word or e[0] == word]
            if not entries:
                entries = [(x, y, "auto", "pair") for x, y in self.proposals if x == word]
            self.prepare(entries)
        self.build()
        if word and all(entry.old != word for entry in self.entries):
            raise ValueError("Word outside current batch. Inspect the current mapping first.")
        row = max(self.full, key=merit) if self.full else None
        details = row["details"] if row else self.baseline
        print("Structure passed. Behavioral evidence", row["id"] if row else "original replies only")
        displayed = set()
        for entry in self.entries:
            if not word or word == entry.old:
                report_behavior(entry, details, displayed)
        if not row or not success(row):
            print("Behavior unverified. No acceptance.")
            return
        path = self.review_path(row)
        if path.exists():
            review = json.loads(path.read_text())
            print("Mapping review", review["verdict"], "by", review["reviewer"])
        else:
            print("Independent review pending for", row["id"], "Use vocab review FILE.")
        print("Final evaluation on unseen cases remains separate.")

    def review_path(self, row):
        number = row["id"].split("/")[-1]
        return self.session.folder / f"review-{number}.json"

    def review(self, path):
        if not self.full:
            raise ValueError("No batch to review")
        row = max(self.full, key=merit)
        review = read_review(path, row)
        with self.review_path(row).open("x") as file:
            json.dump(review, file)
        self.verify()

    def command(self, fields):
        match fields:
            case ["discover", "krama"]:
                self.inspect()
            case ["inspect", word]:
                self.inspect(word)
            case ["suggest", old, new, key] if re.fullmatch("R[1-8]", key):
                i = int(key[1:])-1
                if not self.baseline["grades"][i]["reasons"]:
                    raise ValueError("Cite a failed public case")
                self.agents[old, new].add(i)
                self.inspect(old)
            case ["prefer", new, "over", old, *options]:
                scope = requested_scope(options)
                self.prepare([(old, new, scope, "explicit")])
            case ["apply", path]:
                self.prepare(read_dictionary(path))
            case ["review", path]:
                self.review(path)
            case ["verify"]:
                self.verify()
            case ["verify", word]:
                self.verify(word)
            case ["compose"]:
                self.build()
                self.joint = self.make_examples(self.entries)
                self.attempt(self.joint, "contrast", 1.0)
            case ["probe"]:
                self.probe()
            case ["probe", factor]:
                self.probe(float(factor))
            case ["refine", count]:
                self.refine(int(count))
            case ["conflicts"]:
                self.conflicts()
            case _:
                raise ValueError("Use vocab discover krama, prefer NEW over OLD, verify or probe")

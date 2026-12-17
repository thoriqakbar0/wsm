"""Resolve public vocabulary examples before loading inference dependencies."""

from collections import defaultdict
from dataclasses import dataclass
import json
from pathlib import Path
import re

DICTIONARY = Path(__file__).resolve().parents[1] / "adapters/javanese-vocab.tsv"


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


def plan(old, new, when):
    spellings = read_dictionary(DICTIONARY.with_name("javanese-spelling.tsv"))
    if when == "auto" and (old, new) == spellings[0][:2]:
        return dict(scope="paired", targets=[x[0] for x in spellings[1:]],
                    controls=[x[1] for x in spellings[1:]])
    cases = json.loads(DICTIONARY.with_name("javanese-public.json").read_text())
    item, = mappings([(old, new, when, "explicit")], discover(cases))
    return dict(scope=when, targets=case_ids(item.targets), controls=case_ids(item.controls))

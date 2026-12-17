"""Try a spelling preference in paired contexts outside the eight scored replies."""

from pathlib import Path

import torch

from wsm.adapters.inkling import Comparison
from wsm.edits.stopping import capture_head
from wsm.edits.vocabulary import Example, Mapping, combine, replace_word

SPELLING = Path(__file__).resolve().parents[1] / "adapters/javanese-spelling.tsv"


def read_pairs(path):
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    rows = [line.split("\t") for line in lines if line and not line.startswith("#")]
    if len(rows) < 2 or any(len(row) != 2 or not all(row) for row in rows):
        raise ValueError("Supply a spelling pair followed by tab-separated target/control prompts")
    old, new = rows[0]
    if not old.isalpha() or not new.isalpha() or old.lower() == new.lower():
        raise ValueError("Supply two different spellings")
    targets, controls = zip(*rows[1:], strict=True)
    return old.lower(), new.lower(), targets, controls


def check_spelling(before, after, old, new):
    """Check the exact changed word and preserve the rest of each decoded reply."""
    count = len(before) // 2
    if not count or len(before) % 2 or len(before) != len(after) or before[count:] != after[count:]:
        return False
    for i, text in enumerate(before[:count]):
        parts = replace_word(text, old, new)
        if not parts:
            return False
        prefix, source, preferred = parts
        if after[i] != prefix + preferred + text[len(prefix) + len(source):]:
            return False
    return True


@torch.no_grad()
def spell(session, tracer, path=SPELLING, factor=2.6):
    if session.stop_reason() or not 0 < factor <= 4:
        raise ValueError("Check the trial budget and use a factor between 0 and 4")
    old, new, targets, controls = read_pairs(path)
    base = tracer.base
    model = base.model.model
    if model.lm_head.weight.data_ptr() == model.model.language_model.embed_tokens.weight.data_ptr():
        raise ValueError("Tied output embeddings are unsupported")

    prompts = targets + controls
    comp = Comparison(base.model, base.judge, [dict(prompt=p) for p in prompts])
    count = len(targets)

    tracer.spend(2)
    tokens, states, used = capture_head(base, tracer.memory - tracer.used)
    if tokens != session.current["details"]["tokens"]:
        raise ValueError("Parent replay failed")

    before, paired, _ = capture_head(comp, tracer.memory - tracer.used - used)
    decode = base.model.tokenizer.batch_decode
    replies = decode(before, skip_special_tokens=True)

    mapping = Mapping(old, new, "paired", list(range(count)), list(range(count, 2 * count)), "dictionary")
    examples = []
    for i in range(count):
        print("Target", repr(replies[i][:90]), "control", repr(replies[count+i][:90]))
        if not replace_word(replies[i], old, new):
            raise ValueError(f"Target {i+1} lacks {old}")
        examples.append(Example(comp, dict(replies=replies), mapping, i, count + i))

    protected = [step[i] for i, ids in enumerate(tokens) for step in states[:len(ids)]]
    for i in range(count, len(before)):
        protected.extend(step[i] for step in paired[:len(before[i])])
    matrix = torch.stack(protected).float().T
    basis = torch.linalg.qr(matrix.cpu(), mode="reduced").Q.to(matrix.device)
    updates, steps = combine(examples, "contrast", factor, basis)
    evidence = dict(method="spelling", old=old, new=new, factor=factor, steps=steps,
                    prompts=prompts, before=before)

    def measure(details):
        actual = comp.generate()
        text = decode(actual, skip_special_tokens=True)
        exact = check_spelling(replies, text, old, new)
        safe = actual[count:] == before[count:] and details["tokens"] == tokens

        scores = [e.measure(dict(replies=text)) for e in examples]
        details["spelling"] = {
            "tokens": actual, "replies": text, "scores": scores,
            "exact": exact, "preserved": safe, "passed": exact and safe,
        }

    row = session.try_rows(updates, evidence, measure=measure, kind="spelling")
    result = row["details"]["spelling"]
    print(row["id"], old, "→", new, "rows", *row["rows"], "preserved", result["preserved"],
          "exact", result["exact"], "restored", row["restored"])
    for score in result["scores"]:
        print(f'Target {score["case"]}  log preference {score["original"]:.3f} → '
              f'{score["margin"]:.3f}  generated {score["generated"]}')
    for reply in result["replies"]:
        print(repr(reply[:100]))
    return row

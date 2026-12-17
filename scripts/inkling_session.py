"""Inspect, probe and optionally refine local Inkling weights with the WSM SDK."""

import argparse
import hashlib
import json
from pathlib import Path
import shlex

from transformers import AutoTokenizer

from inkling_gepa import Comparison, LAYERS, fingerprint
from inkling_judge import LocalJudge
from inkling_packed import load_model
from inkling_probe import CASES, WEIGHT
from wsm import WeightModel
from wsm.comparison import EditSession, Region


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


def build(args):
    cases = json.loads(CASES.read_text())
    identity = hashlib.sha256()
    for folder in (args.base, args.judge):
        identity.update(fingerprint(folder).encode())
    identity.update(CASES.read_bytes())
    for script in ("inkling_packed", "inkling_probe", "inkling_judge", "inkling_gepa"):
        identity.update(Path(__file__).with_name(script + ".py").read_bytes())

    tokenizer = AutoTokenizer.from_pretrained(args.base, local_files_only=True)
    handle = WeightModel(load_model(args.base), tokenizer)
    comparison = Comparison(handle, LocalJudge(args.judge), cases)
    activity = {}
    hooks = capture_activity(handle.model, activity)
    try:
        initial = comparison.generate()
    finally:
        for hook in hooks:
            hook.remove()

    # Reuse the instrumented baseline instead of charging another inference pass.
    first = [initial]

    def evaluate():
        tokens = first.pop() if first else comparison.generate()
        result = comparison.assess(tokens)
        return dict(krama=result["krama"], ngoko=result["ngoko"], meaning=result["meaning"],
                    overall=result["score"], details=result)

    regions = sorted(activity, key=activity.get, reverse=True)
    approved = regions[:args.regions]
    session = EditSession(
        handle, evaluate, approved, identity=identity.hexdigest(), history=args.history,
        attempts=args.attempts, target="krama", activity={r: activity[r] for r in approved},
        hypothesis="Hypothesis: listener cues may affect other layers. Compare the failed "
                   "teacher and grandparent cases in a different layer. Look for a Krama gain "
                   "with no drop in Ngoko or meaning.",
    )
    return session, comparison, initial


def scores(metrics):
    return (f'Krama {metrics["krama"]}/2  Ngoko {metrics["ngoko"]}/3  '
            f'Meaning {metrics["meaning"]}/8  Overall {metrics["overall"]:.3f}')


def location(row):
    loc = row["location"]
    return f'{loc["tensor"]}[{loc["start"]}:{loc["stop"]}] ×{row["scale"]:g}'


def inspect(session):
    print("Baseline", scores(session.baseline["metrics"]))
    print(f"Session {session.id}   {session.remaining} remaining   "
          "Activity from baseline, zero extra passes")
    print("ID           Layer   Rows          Activity   Best Krama delta   Suggested scale")
    suggestions = session.inspect()
    for item in suggestions:
        loc = item.region
        rows = f"{loc.start}:{loc.stop}"
        gain = "untested" if item.gain is None else f"{item.gain:+g} ({item.evidence})"
        print(f"{item.id:12} {loc.tensor.split('.')[3]:5}   {rows:12}  {item.activity:7.3f}"
              f"    {gain:24} {item.scale or 'none'}")
    if session.remaining:
        print(f"Try  probe {suggestions[0].id}")
    return suggestions[0].id


def show(result):
    for row in result.attempts:
        print(f'{row["id"]}  {row["region"]}  ×{row["scale"]}  {scores(row["metrics"])}'
              f'  Krama change {row["delta"]:+g}')
    print(f"{result.reason}   {result.remaining} remaining   {result.evidence}")
    print(result.recommendation)
    for key, scale in result.untested:
        print(f"Untested  {key} ×{scale:g}")
    if result.reason == "plateau":
        for row in result.attempts[-4:]:
            failures = [str(i) for i in (6, 8) if not row["details"]["grades"][i - 1]["register"]]
            print(row["id"], "Failed Krama cases", ", ".join(failures) or "none", flush=True)


def show_attempt(session, attempt):
    row = next((r for r in session.history() if r["id"] == attempt), None)
    if row is None or row["status"] != "completed":
        print("Choose a completed ID from history.")
        return
    print(location(row), scores(row["metrics"]))
    for i, reply in enumerate(row["details"]["replies"], 1):
        print(i, reply)


def command(session, fields, last):
    match fields:
        case ["inspect"]:
            inspect(session)
        case ["probe", key]:
            last = session.probe(key)
            show(last)
        case ["try", key, scale]:
            if not session.remaining:
                print("Budget exhausted. Use history or quit.")
                return last
            row = session.try_edit(key, scale=float(scale))
            last = None
            print(row["id"], scores(row["metrics"]), "Krama change", row["delta"])
        case ["refine", count] if last:
            last = session.refine(last, max_attempts=int(count))
            show(last)
        case ["history"] | ["history", _]:
            for row in session.history(*fields[1:]):
                change = f'Krama change {row["delta"]:+g}' if "delta" in row else ""
                print(row["id"], location(row), row["status"], change)
        case ["show", attempt]:
            show_attempt(session, attempt)
        case _:
            print("Use inspect first, then probe ID before refine COUNT.")
    return last


def shell(session):
    last = None
    inspect(session)
    print("Commands   inspect | probe ID | try ID SCALE | refine COUNT | history [ID] | show ATTEMPT | quit")
    while True:
        try:
            fields = shlex.split(input("wsm> "))
            if fields == ["quit"]:
                return
            last = command(session, fields, last)
        except EOFError:
            return
        except ValueError as error:
            print(error)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("base", "judge", "history"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--attempts", type=int, required=True)
    parser.add_argument("--regions", type=int, default=5)
    parser.add_argument("--probe", action="store_true", help="Probe the first suggestion and exit")
    parser.add_argument("--refine", type=int, help="Allow up to N additional attempts after probe")
    args = parser.parse_args()
    if args.regions < 1 or args.attempts < 1 or args.refine is not None and (
            not args.probe or args.refine < 1):
        parser.error("Use positive counts and supply --probe with --refine")

    session, comparison, initial = build(args)
    if args.probe:
        result = session.probe(inspect(session))
        show(result)
        if args.refine:
            show(session.refine(result, max_attempts=args.refine))
    else:
        shell(session)

    if comparison.generate() != initial:
        raise RuntimeError("Original token replay failed")
    print("Original tokens matched on all eight prompts. No export.")


if __name__ == "__main__":
    main()

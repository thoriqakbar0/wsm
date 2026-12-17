"""Inspect, probe and optionally refine local Inkling weights with the WSM SDK."""

import argparse
import hashlib
import json
from pathlib import Path
import shlex

from transformers import AutoTokenizer

from inkling_gepa import Comparison, LAYERS, fingerprint
from inkling_judge import LocalJudge
from inkling_stop import Stopping
from inkling_spelling import spell, SPELLING
from inkling_vocab import Vocabulary, method_name
from inkling_trace import Tracer, capture_for, sites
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
        storage_bytes=args.storage_mib * 1024**2,
        checkpoint_every=getattr(args, "checkpoint_every", None),
        checkpoint_ms=getattr(args, "checkpoint_ms", None),
        attempts=args.attempts, target="krama", activity={r: activity[r] for r in approved},
        hypothesis="Hypothesis: listener cues may affect other layers. Compare the failed "
                   "teacher and grandparent cases in a different layer. Look for a Krama gain "
                   "with no drop in Ngoko or meaning.",
    )
    tracer = Tracer(comparison, initial, session.identity, capture, memory, args.trace_passes)
    return session, comparison, initial, tracer


def scores(metrics):
    return (f'Krama {metrics["krama"]}/2  Ngoko {metrics["ngoko"]}/3  '
            f'Meaning {metrics["meaning"]}/8  Overall {metrics["overall"]:.3f}')


def location(row):
    if "rows" in row:
        method = method_name(row["evidence"]["method"])
        return f'{row["tensor"]} rows {",".join(map(str, row["rows"]))} {method}'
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


def show_steps(steps):
    for step in steps:
        for token in step["tokens"]:
            print("R" + str(step["case"]), repr(token["prefix"]), *token["prior"],
                  "→", token["token"], token["direction"], "strength", token["strength"])


def show_attempt(session, attempt):
    row = next((r for r in session.history() if r["id"] == attempt), None)
    if row is None or row["status"] != "completed":
        print("Choose a completed ID from history.")
        return
    print(location(row), scores(row["metrics"]))
    if row.get("kind") == "stopping":
        print("Stopping checks passed", row["details"]["stopping"]["passed"])
    if row.get("kind") == "vocab":
        show_steps(row["evidence"]["steps"])
    for i, reply in enumerate(row["details"]["replies"], 1):
        print(i, reply)


def print_history(row):
    change = f'Krama change {row["delta"]:+g}' if "delta" in row else ""
    recovery = "recorded" if row.get("patch") else row.get("recovery_error", "unavailable")
    print(row["id"], location(row), row["status"], change, "recovery", recovery)
    if "read_ms" in row:
        status = row.get("checkpoint") or row.get("checkpoint_error", "none")
        print("  Row read ms", round(row["read_ms"], 3), "checkpoint", status)


def command(session, fields, last):
    match fields:
        case ["use", ref]:
            current = session.use(ref)
            print("Active", current.get("id", "original"), scores(current["metrics"]))
            print(current["details"]["replies"][7])
            return None
        case ["checkpoint", name]:
            session.checkpoint(name)
            print("Checkpoint", name, session.parent)
        case ["storage"]:
            usage = session.storage()
            print("Recovery bytes", usage["used"], "/", usage["limit"],
                  "named", usage["checkpoints"], "automatic", usage["automatic"])
            print("Interval", session.checkpoint_every, "read threshold ms", session.checkpoint_ms)
            for path in sorted(session.names.glob("*.json")):
                print(path.stem, json.loads(path.read_text())["attempt"])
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
                print_history(row)
        case ["show", attempt]:
            show_attempt(session, attempt)
        case _:
            print("Use inspect first, then probe ID before refine COUNT.")
    return last


def trace_command(tracer, fields, baseline):
    match fields:
        case ["run", *words] if words:
            tracer.run(" ".join(words))
        case ["replies"]:
            for key, ((comp, tokens, _, _), i) in tracer.runs.items():
                print(key, comp.model.tokenizer.decode(tokens[i], skip_special_tokens=True)[:150])
        case ["capture", mode]:
            cap = capture_for(tracer.base, mode, tracer.memory - tracer.used)
            tracer.mode = mode
            print("Future runs", mode, "effective", cap.mode, "bytes", cap.size, cap.reason)
        case ["diagnose" | "trace", "krama"]:
            tracer.diagnose(baseline)
        case ["trace", key, *args]:
            index = None
            if len(args) >= 2 and args[-2] == "--occurrence":
                index = int(args.pop())
                args.pop()
            if len(args) == 3 and args[1] == "--prefer":
                tracer.trace(key, args[0], args[2], index)
            elif len(args) <= 1:
                tracer.trace(key, *args, index=index)
            else:
                raise ValueError("trace ID [fragment --prefer alternative] [--occurrence N]")
        case _:
            raise ValueError("Use replies, run PROMPT, trace R1, diagnose krama or capture MODE")
    tracer.status()


def verify_current(session, tracer):
    current = session.current
    details = current["details"]
    control = details.get("stopping")
    spelling = details.get("spelling")
    tracer.spend(2 if control or spelling else 1)
    if tracer.base.generate() != details["tokens"]:
        raise ValueError("Public token replay failed for this parent")
    print("Verified all eight public replies", current.get("id", "original"))
    if spelling:
        cases = [dict(prompt=p) for p in current["evidence"]["prompts"]]
        if Comparison(tracer.base.model, tracer.base.judge, cases).generate() != spelling["tokens"]:
            raise ValueError("Spelling replay failed")
        print("Verified spelling replies. Checks passed", spelling["passed"])
    if control:
        evidence = current["evidence"]
        prompts = evidence.get("control_prompts") or [evidence["control_prompt"]]
        pairs = Comparison(tracer.base.model, tracer.base.judge, [dict(prompt=p) for p in prompts])
        expected = control["pair_tokens"]
        if pairs.generate() != (expected if "control_prompts" in evidence else [expected]):
            raise ValueError("Paired control token replay failed")
        print("Verified paired replies", len(prompts), "stopping checks passed", control["passed"])


def inspect_stop(session, tracer, args):
    if not tracer or len(args) > 2:
        raise ValueError("Use inspect stopping R8 [FRAGMENT [OCCURRENCE]]")
    fragment = args[0] if args else None
    index = int(args[1]) if len(args) == 2 else None
    return Stopping(session, tracer, fragment, index)


def probe_stop(stopping):
    if not stopping:
        raise ValueError("Inspect stopping R8 first")
    stopping.probe()


def shell(session, tracer=None):
    last = stopping = None
    inspect(session)
    print("Commands   inspect | probe ID | try ID SCALE | refine COUNT | history [ID] | show ATTEMPT | quit")
    print("use ATTEMPT|NAME|original | checkpoint NAME | storage | verify")
    if tracer:
        session.allow_output("lm_head.weight")
        vocab = Vocabulary(session, tracer.base, tracer.runs["R1"][0][2])
        print("vocab spell [FILE [FACTOR]]   default mangga → monggo")
        print("vocab compose | inspect stopping R8 [FRAGMENT [OCCURRENCE]] | probe stopping")
        print("vocab discover krama | vocab prefer kulo over aku | vocab verify")
        print("vocab apply FILE | vocab probe [FACTOR] | vocab refine N | inspect conflicts")
        tracer.status()
        print("replies | run PROMPT | trace R8 aku --prefer kulo --occurrence 1")
        print("diagnose krama | capture auto|full|replay")
    while True:
        try:
            fields = shlex.split(input("wsm> "))
            if fields == ["quit"]:
                return
            if fields == ["verify"] and tracer:
                verify_current(session, tracer)
                continue
            if fields[:3] == ["inspect", "stopping", "R8"]:
                stopping = None
                stopping = inspect_stop(session, tracer, fields[3:])
                continue
            if fields == ["probe", "stopping"]:
                probe_stop(stopping)
                last = None
                continue
            if tracer and fields[:2] == ["vocab", "spell"] and len(fields) <= 4:
                path = fields[2] if len(fields) >= 3 else SPELLING
                spell(session, tracer, path, *map(float, fields[3:]))
                last = None
                continue
            if session.state and fields and fields[0] in {"vocab", "trace", "run", "diagnose", "replies"}:
                raise ValueError("Use original before working with original captures")
            if tracer and fields and fields[0] == "vocab":
                vocab.command(fields[1:])
                last = None
            elif tracer and fields == ["inspect", "conflicts"]:
                vocab.conflicts()
            elif tracer and fields and fields[0] in {"run", "capture", "replies", "trace", "diagnose"}:
                trace_command(tracer, fields, session.baseline["details"])
            else:
                last = command(session, fields, last)
        except EOFError:
            return
        except (ValueError, OSError) as error:
            print(error)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("base", "judge", "history"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--attempts", type=int, required=True)
    parser.add_argument("--checkpoint-every", type=int, help="Pack a sparse snapshot every N trials")
    parser.add_argument("--checkpoint-ms", type=float, help="Pack when row reads take this long")
    parser.add_argument("--storage-mib", type=int, default=1024)
    parser.add_argument("--regions", type=int, default=5)
    parser.add_argument("--probe", action="store_true", help="Probe the first suggestion and exit")
    parser.add_argument("--refine", type=int, help="Allow up to N additional attempts after probe")
    parser.add_argument("--capture", choices=("auto", "replay", "full"), default="auto")
    parser.add_argument("--capture-mib", type=int, default=128)
    parser.add_argument("--trace-passes", type=int, default=6)
    args = parser.parse_args()
    if min(args.capture_mib, args.trace_passes) < 0:
        parser.error("Use nonnegative capture and trace budgets")
    if args.regions < 1 or args.attempts < 1 or args.refine is not None and (
            not args.probe or args.refine < 1):
        parser.error("Use positive counts and supply --probe with --refine")

    session, comparison, initial, tracer = build(args)
    if args.probe:
        result = session.probe(inspect(session))
        show(result)
        if args.refine:
            show(session.refine(result, max_attempts=args.refine))
    else:
        shell(session, tracer)

    session.use("original")
    if comparison.generate() != initial:
        raise RuntimeError("Original token replay failed")
    print("Original tokens matched on all eight prompts. No export.")


if __name__ == "__main__":
    main()

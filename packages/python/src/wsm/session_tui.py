"""Plain-text commands for the installed WSM session."""

import json
import shlex

from .configuration import open_model


def scores(metrics):
    if "completed" in metrics:
        return f'Ended {metrics["completed"]}/8   Meaning, register and naturalness unverified'
    return (f'Krama {metrics["krama"]}/2  Ngoko {metrics["ngoko"]}/3  '
            f'Meaning {metrics["meaning"]}/8  Overall {metrics["overall"]:.3f}')


def location(row):
    if "rows" in row:
        method = row["evidence"]["method"]
        return f'{row["tensor"]} rows {",".join(map(str, row["rows"]))} {method}'
    loc = row["location"]
    return f'{loc["tensor"]}[{loc["start"]}:{loc["stop"]}] ×{row["scale"]:g}'


def inspect(session):
    print("Baseline", scores(session.baseline["metrics"]))
    print(f"Session {session.id}   {session.remaining} remaining   "
          "Activity from baseline, zero extra passes")
    print("ID           Layer   Rows          Activity   Best", session.target, "delta   Suggested scale")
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
              f'  Target change {row["delta"]:+g}')
    print(f"{result.reason}   {result.remaining} remaining   {result.evidence}")
    print(result.recommendation)
    for key, scale in result.untested:
        print(f"Untested  {key} ×{scale:g}")
    if result.reason == "plateau" and "krama" in result.attempts[-1]["metrics"]:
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
    if row.get("kind") == "spelling":
        print("Spelling checks passed", row["details"]["spelling"]["passed"])
    if row.get("kind") == "vocab":
        show_steps(row["evidence"]["steps"])
    for i, reply in enumerate(row["details"]["replies"], 1):
        print(i, reply)


def print_history(row):
    change = f'Target change {row["delta"]:+g}' if "delta" in row else ""
    recovery = "recorded" if row.get("patch") else row.get("recovery_error", "unavailable")
    print(row["id"], location(row), row["status"], change, "recovery", recovery)
    details = row.get("details", {})
    if "spelling" in details:
        check = details["spelling"]
        print("  Exact spelling", check["exact"], "controls preserved", check["preserved"])
    if "completed" in row.get("metrics", {}):
        print("  Meaning, register and naturalness unverified")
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
            print(row["id"], scores(row["metrics"]), "Target change", row["delta"])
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


TRACE_SOURCES = {
    "summary": "Original summaries. Use a fragment for detailed replay.",
    "capture": "Original capture",
    "replay": "Verified token replay",
}


def show_trace(result):
    print(result["reply_id"], "step", result["step"], "reply", result["reply"])
    print(TRACE_SOURCES[result["source"]])
    for item in result["sites"]:
        print(f'{item["site"]:6} pass {item["visit"]}   activation norm {item["norm"]:.4f}')
    if result["alternative_token"] is not None:
        print("Prefix", repr(result["prefix"]), "next token", result["token"],
              "alternative", result["alternative_token"], "score difference", result["score_difference"])
        print("Generated piece", repr(result["token_text"]),
              "alternative piece", repr(result["alternative_text"]))
        print("First aligned token only. Use vocab for whole continuations.")


def show_diagnosis(report):
    print("Targets", *report["targets"], "  controls", *report["controls"],
          "  explicit cues excluded from public scores")
    for key in report["targets"]:
        explicit = report["explicit"][key]
        print(key, "ordinary", report["ordinary"][key]["register"], "explicit",
              explicit["register"], explicit["reply"][:150])
    if report["source"]:
        print(TRACE_SOURCES[report["source"]])
    for key, item in report["associations"].items():
        print(f'{key} association {item["site"]} visit {item["visit"]} distance {item["distance"]:.3f}',
              "first donor token", item["token"], "score shift", round(item["score_shift"], 3))
    if report["skipped"]:
        print("Transfer skipped.", report["skipped"])
        return
    transfer = report["transfer"]
    print("Temporary transfer", transfer["reply_id"], transfer["site"], "visit", transfer["visit"],
          "Original tokens restored.")
    for key, after in transfer["results"].items():
        before = report["ordinary"][key]
        print(key, *(f"{k} {before[k]} -> {after[k]}" for k in ("meaning", "natural", "register")))


def trace_command(model, fields):
    from .inspection.tracing import capture_for
    tracer = model.tracer
    match fields:
        case ["run", *words] if words:
            print(*tracer.run(" ".join(words)))
        case ["replies"]:
            for key, reply in model.replies().items():
                print(key, reply[:150])
        case ["capture", mode]:
            cap = capture_for(tracer.base, mode, tracer.memory - tracer.used)
            tracer.mode = mode
            print("Future runs", mode, "effective", cap.mode, "bytes", cap.size, cap.reason)
        case ["diagnose" | "trace", "krama"]:
            show_diagnosis(model.trace("krama"))
        case ["trace", key, *args]:
            index = None
            if len(args) >= 2 and args[-2] == "--occurrence":
                index = int(args.pop())
                args.pop()
            if len(args) == 3 and args[1] == "--prefer":
                show_trace(model.trace(key, args[0], args[2], index))
            elif len(args) <= 1:
                show_trace(model.trace(key, *args, index=index))
            else:
                raise ValueError("trace ID [fragment --prefer alternative] [--occurrence N]")
        case _:
            raise ValueError("Use replies, run PROMPT, trace R1, diagnose krama or capture MODE")
    tracer.status()


def inspect_stop(model, args):
    if len(args) > 2:
        raise ValueError("Use inspect stopping R8 [FRAGMENT [OCCURRENCE]]")
    fragment = args[0] if args else None
    index = int(args[1]) if len(args) == 2 else None
    return model.inspect_stopping(fragment, index)


def probe_stop(stopping):
    if not stopping:
        raise ValueError("Inspect stopping R8 first")
    stopping.probe()


def preference(model, fields):
    if len(fields) < 4 or fields[2] != "over":
        raise ValueError("Use prefer NEW over OLD")
    args = fields[4:]
    options = {}
    while args:
        flag = args.pop(0)
        if flag == "--dry-run":
            options["dry_run"] = True
        elif flag == "--attempts" and args:
            options["attempts"] = int(args.pop(0))
        elif flag == "--when" and args:
            options["when"] = args.pop(0)
        else:
            raise ValueError("Use --dry-run, --attempts N or --when R8/R7")
    result = model.prefer(fields[1], over=fields[3], **options)
    for key, value in result.items():
        if key != "result":
            print(key, value)


def settings(model):
    values = model.inspect()
    sources = values.pop("sources")
    for key, value in values.items():
        print(key, value, sources[key])


def review(model, fields):
    match fields:
        case ["review", ref, "pass" | "fail" as verdict]:
            record = model.review(ref, passed=verdict == "pass")
        case ["review", ref, reply, "--expected", expected]:
            record = model.review(ref, reply=reply, expected=expected)
        case ["review", ref, comment]:
            record = model.review(ref, comment)
        case _:
            raise ValueError('Use review ID pass|fail|"comment" or review ID R8 --expected "text"')
    print("Recorded agent feedback", record["attempt"])


def show_history(model):
    for row in model.history():
        print_history(row)
        for item in row["reviews"]:
            verdict = {True: "pass", False: "fail", None: ""}[item["passed"]]
            print("  Agent", verdict, item["comment"] or "")
            if item["expected"]:
                print("  Expected", item["reply"] or "", item["expected"])


def basic(model, fields):
    match fields:
        case ["inspect"]:
            settings(model)
        case ["prefer", *_]:
            preference(model, fields)
        case ["review", *_]:
            review(model, fields)
        case ["history"]:
            show_history(model)
        case ["verify"]:
            model.verify()
        case ["run" | "trace" | "diagnose" | "capture" | "replies", *_]:
            if "session" in vars(model) and model.session.state:
                raise ValueError("Use original before working with original captures")
            trace_command(model, fields)
        case _:
            return False
    return True


class Shell:
    def __init__(self, model):
        self.model = model
        self.last = self.stopping = self.vocab = None

    def dispatch(self, fields):
        if not fields or basic(self.model, fields):
            return
        session, tracer = self.model.session, self.model.tracer
        self.model.pending = None

        if fields == ["inspect", "regions"]:
            inspect(session)
        elif fields[:3] == ["inspect", "stopping", "R8"]:
            self.stopping = None
            self.stopping = inspect_stop(self.model, fields[3:])
        elif fields == ["probe", "stopping"]:
            probe_stop(self.stopping)
            self.last = None
        elif fields[:2] == ["vocab", "spell"] and len(fields) <= 4:
            from .edits.spelling import spell, SPELLING
            path = fields[2] if len(fields) >= 3 else SPELLING
            spell(session, tracer, path, *map(float, fields[3:]))
        elif fields[:1] == ["vocab"] or fields == ["inspect", "conflicts"]:
            self.vocabulary(fields, session, tracer)
        else:
            self.last = command(session, fields, self.last)

    def vocabulary(self, fields, session, tracer):
        from .edits.vocabulary import Vocabulary
        if session.state:
            raise ValueError("Use original before working with original captures")
        if self.vocab is None:
            self.vocab = Vocabulary(session, tracer.base, tracer.runs["R1"][0][2])
        self.vocab.command(fields[1:])
        self.last = None

    def loop(self):
        basic(self.model, ["inspect"])
        print("inspect regions | probe ID | try ID SCALE | refine N | run PROMPT | replies | trace R8")
        print("prefer NEW over OLD [--dry-run] | vocab spell | vocab apply FILE | vocab compose")
        print("inspect stopping R8 | probe stopping | history | show ID | use ID|original")
        print("checkpoint NAME | storage | verify | review ID pass|fail|COMMENT | quit")
        while True:
            try:
                fields = shlex.split(input("wsm> "))
                if fields == ["quit"]:
                    return
                self.dispatch(fields)
            except EOFError:
                return
            except (ValueError, OSError) as error:
                print(error)


def run(*, probe=False, refine=None, **options):
    if refine is not None and (not probe or refine < 1):
        raise ValueError("Use --probe with a positive --refine count")
    with open_model(**options) as model:
        if probe:
            session = model.session
            result = session.probe(inspect(session))
            show(result)
            if refine:
                show(session.refine(result, max_attempts=refine))
        else:
            Shell(model).loop()
        if "session" in vars(model):
            model.use("original")
            if model.tracer.base.generate() != model.loaded[1]:
                raise RuntimeError("Original token replay failed")
            print("Original tokens matched on all eight prompts. No export.")

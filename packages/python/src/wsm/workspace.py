"""Small public interface to a single local comparison."""

from functools import cached_property
import json
from uuid import uuid4

from .comparison import _write, read_attempts
from .edits.scope import plan


class Preferences:
    def __init__(self, workspace):
        self.workspace = workspace

    def prefer(self, new, *, over, dry_run=False, attempts=1, when="auto"):
        if type(attempts) is not int or attempts < 1:
            raise ValueError("Use a positive attempt limit")
        old, new = over.lower(), new.lower()
        scope = plan(old, new, when)
        spelling = scope["scope"] == "paired"
        if dry_run:
            return dict(attempts=0, old=old, new=new, **scope,
                        projection="lm_head.weight", strength="requires token scores")

        owner = self.workspace
        session = owner.session
        tracer = owner.tracer
        from .edits.spelling import spell
        from .edits.vocabulary import Vocabulary, success

        owner.pending = None
        if session.stop_reason():
            return dict(attempts=0, ids=[], reason=session.stop_reason(),
                        remaining=session.remaining, result=None)
        if not spelling:
            if session.state:
                raise ValueError("Use original before editing the baseline vocabulary examples")
            vocab = Vocabulary(session, tracer.base, tracer.runs["R1"][0][2])
            vocab.prepare([(old, new, when, "explicit")])
            vocab.build()
        rows = []
        reason = "attempt limit"
        factor = 2.6 if spelling else 1.0
        for _ in range(attempts):
            if session.stop_reason():
                reason = session.stop_reason()
                break
            if spelling and tracer.remaining < 2:
                reason = "need two trace passes"
                break
            if spelling:
                row = spell(session, tracer, factor=factor)
                measured = row["details"]["spelling"]
                passed = measured["passed"]
                generated = all(score["generated"] for score in measured["scores"])
            else:
                method = "context" if when == "global" else "contrast"
                row = vocab.attempt(vocab.examples, method, factor)
                passed = success(row)
                generated = all(score["generated"] for score in row["details"]["words"])
            rows.append(row)
            owner.pending = row["id"]
            if passed:
                reason = "goal"
                break
            # Reduce collateral changes once the preference is visible.
            factor *= 0.8 if generated else 1.25
            if factor > 4 or factor < 0.1:
                reason = "strength limit"
                break
        if rows and tracer.base.judge is None:
            print("Meaning, register and naturalness unverified")
        return dict(attempts=len(rows), ids=[r["id"] for r in rows], reason=reason,
                    remaining=session.remaining, result=rows[-1] if rows else None)


class Workspace:
    def __init__(self, settings):
        self.pending = None
        self.settings = settings
        self.vocab = Preferences(self)

    @cached_property
    def loaded(self):
        try:
            from .adapters.inkling import load
            return load(self.settings)
        except ImportError as error:
            raise ValueError(f"Inkling needs {error.name}. Install wsm[inkling] on a CUDA host.") from error

    @property
    def tracer(self):
        return self.loaded[2]

    @cached_property
    def session(self):
        loaded = self.loaded
        from .adapters.inkling import start
        return start(self.settings, loaded)

    def inspect(self):
        values = dict(vars(self.settings))
        sources = dict(values.pop("sources"))
        values["model"] = str(values.pop("base"))
        values["judge"] = str(values["judge"] or "unavailable")
        values["history"] = str(values["history"])
        values["capabilities"] = "inspect, generate, replies, trace, prefer, recover, review"
        sources["capabilities"] = "adapter"
        for key in values:
            sources.setdefault(key, "default")
        return dict(values, sources=sources)

    def inspect_stopping(self, fragment=None, index=None):
        session = self.session
        from .edits.stopping import Stopping
        return Stopping(session, self.tracer, fragment, index)

    def generate(self, prompt):
        # A reply from a recovered edit cannot be traced against the original weights.
        edited = "session" in vars(self) and self.session.state
        _, reply = self.tracer.run(prompt, retain=not edited)
        return reply

    def _original_tracer(self):
        if "session" in vars(self) and self.session.state:
            raise ValueError("Use original before tracing the baseline")
        return self.tracer

    def replies(self):
        """Return the full text of each live reply, keyed by its session-local ID."""
        tracer = self._original_tracer()
        return {key: tracer.reply(key) for key in tracer.runs}

    def trace(self, reply, fragment=None, prefer=None, index=None):
        """Return JSON-ready token evidence or the public 'krama' comparison.

        Select repeated fragments with a one-based index. The score difference
        compares only the first aligned tokens, alternative minus generated.
        """
        tracer = self._original_tracer()
        if reply == "krama":
            if fragment is not None or prefer is not None or index is not None:
                raise ValueError("Use a reply ID for a fragment or token comparison")
            return tracer.diagnose(self.session.baseline["details"])
        return tracer.trace(reply, fragment, prefer, index)

    def prefer(self, *args, **options):
        return self.vocab.prefer(*args, **options)

    def history(self):
        if "session" in vars(self):
            attempts = self.session.history()
        else:
            attempts = [row for path in sorted(self.settings.history.glob("*/session.json"))
                        for row in read_attempts(path.parent)]
        reviews = {}
        for path in sorted(self.settings.history.glob("reviews/*.json")):
            feedback = json.loads(path.read_text())
            reviews.setdefault(feedback["attempt"], []).append(feedback)
        return [dict(row, reviews=reviews.get(row["id"], [])) for row in attempts]

    def review(self, attempt, comment=None, *, passed=None, expected=None, reply=None):
        if passed is not None and type(passed) is not bool:
            raise ValueError("Use a boolean verdict")
        if passed is None and not comment and not expected:
            raise ValueError("Supply a verdict, comment or expected reply")
        ref = str(attempt)
        if ref.isdecimal() and "session" in vars(self):
            ref = f"{self.session.id}/{ref}"
        row = next((r for r in self.history() if r["id"] == ref), None)
        if row is None:
            raise ValueError("Choose a qualified attempt ID from history")
        actual = reply_text(row, reply, expected)
        record = dict(attempt=ref, source="agent", passed=passed, comment=comment,
                      expected=expected, reply=reply, actual=actual)
        folder = self.settings.history / "reviews"
        folder.mkdir(mode=0o700, exist_ok=True)
        _write(folder / (uuid4().hex + ".json"), record)
        return record

    def use(self, ref):
        current = self.session.use(str(ref))
        self.pending = None
        return current

    def checkpoint(self, name):
        self.session.checkpoint(name)

    def verify(self):
        session = self.session
        if not self.pending:
            return verify_current(session, self.tracer)
        parent = session.current.get("id", "original")
        session.use(self.pending)
        try:
            return verify_current(session, self.tracer)
        finally:
            session.use(parent)

    def close(self):
        if "session" in vars(self):
            self.session.use("original")
        self.pending = None
        self.__dict__.pop("session", None)
        self.__dict__.pop("loaded", None)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def reply_text(row, reply, expected):
    if not reply and not expected:
        return None
    if not row.get("details"):
        raise ValueError("Attempt has no public replies")
    details = row["details"]
    replies = {f"R{i}": text for i, text in enumerate(details.get("replies", []), 1)}
    paired = details.get("spelling", {}).get("replies", [])
    replies.update({f"S{i}": text for i, text in enumerate(paired, 1)})
    if reply:
        if reply not in replies:
            raise ValueError("Unknown reply ID")
        return replies[reply]
    if expected and len(replies) != 1:
        raise ValueError("Choose a public reply R8 or a spelling reply S1 for the correction")
    return next(iter(replies.values())) if expected else None


def verify_current(session, tracer):
    from .adapters.inkling import Comparison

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
    if tracer.base.judge is None:
        print("Meaning, register and naturalness unverified")
    return details

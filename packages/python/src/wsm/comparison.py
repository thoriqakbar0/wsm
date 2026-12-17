"""Single-owner comparison session for trusted, read-only public evaluators."""

from dataclasses import asdict, dataclass
import json
from math import isfinite
from pathlib import Path
from statistics import median
from uuid import uuid4


@dataclass(frozen=True)
class Region:
    tensor: str
    start: int
    stop: int


@dataclass(frozen=True)
class Suggestion:
    id: str
    region: Region
    activity: float | None
    scale: float | None
    evidence: str | None
    gain: float | None


@dataclass(frozen=True)
class Batch:
    session: str
    region: str
    attempts: tuple
    reason: str
    recommendation: str
    remaining: int
    untested: tuple
    evidence: str


def _number(value):
    return type(value) in (float, int) and isfinite(value)


def _write(path, record):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(record, stream, ensure_ascii=False, allow_nan=False)


def read_attempts(folder):
    """Read a session without a live model, retaining interrupted attempts."""
    root = Path(folder)
    for start in sorted(root.glob("start-*.json"), key=lambda p: int(p.stem.split("-")[1])):
        final = root / start.name.replace("start-", "attempt-", 1)
        yield json.loads((final if final.exists() else start).read_text())


def _count(value):
    if type(value) is not int or value < 1:
        raise ValueError("Expected a positive attempt count")
    return value


def _plateau(records, target):
    """Require a flat recent window across at least two regions and two scales."""
    if len(records) < 4:
        return ""
    recent = records[-4:]
    regions = {row["region"] for row in recent}
    scales = {row["scale"] for row in recent}
    if min(len(regions), len(scales)) < 2:
        return ""

    values = [row["metrics"][target] for row in recent]
    center = median(values)
    variation = median(abs(value - center) for value in values)
    gain = max(values[2:]) - max(values[:2])
    if gain > variation:
        return ""
    return (f"Last 4 attempts across {len(regions)} regions and {len(scales)} scales, "
            f"best change {gain:+g}, median absolute deviation {variation:g}")


class EditSession:
    """Compare row-scale edits against the model passed at construction.

    evaluate() returns higher-is-better public metrics and optional JSON 'details'.
    identity must identify the model, parent, task and evaluation settings together.
    The caller owns the model exclusively for the session lifetime.
    """

    def __init__(
        self, model, evaluate, regions, *, identity, history, target, attempts,
        scales=(1.01, 0.99, 1.02, 0.98), goals=None, limits=None, activity=None,
        cost_limit=None, cost_per_edit=1, cancelled=None, hypothesis="",
    ):
        self.model = model
        self.evaluate = evaluate
        self.target = target
        self.goals = {} if goals is None else dict(goals)
        self.limits = {} if limits is None else dict(limits)

        self.remaining = _count(attempts)
        self.cost = cost_per_edit
        self.balance = cost_limit
        self.cancelled = cancelled or (lambda: False)
        self.hypothesis = hypothesis
        self.scales = tuple(scales)

        self.id = uuid4().hex[:12]
        self.identity = identity
        self.records = []
        self._busy = self._broken = False
        self._validate_settings()

        self.regions = {}
        for i, region in enumerate(dict.fromkeys(regions), 1):
            self._weight(region)
            self.regions[f"r{i}-{self.id[:6]}"] = region
        if not self.regions:
            raise ValueError("Supply at least one editable region")

        self.baseline = self._assess()
        self.activity = {} if activity is None else dict(activity)
        if any(r not in self.regions.values() or not _number(v) for r, v in self.activity.items()):
            raise ValueError("Activity must map inspected regions to finite values")

        root = Path(history)
        root.mkdir(mode=0o700, parents=True, exist_ok=True)
        self._past = list(self._history(root))
        self.folder = root / self.id
        self.folder.mkdir(mode=0o700)
        _write(self.folder / "session.json", dict(
            identity=identity, target=target, baseline=self.baseline, attempts=attempts,
            goals=self.goals, limits=self.limits, scales=self.scales, cost_limit=cost_limit,
            cost_per_edit=cost_per_edit, hypothesis=hypothesis,
            regions={key: asdict(value) for key, value in self.regions.items()},
        ))

    def _validate_settings(self):
        if not isinstance(self.identity, str) or not self.identity.strip():
            raise ValueError("Provide a stable model and evaluation identity")
        if not self.scales or any(not _number(s) or s <= 0 or s == 1 for s in self.scales):
            raise ValueError("Use positive finite non-identity scales")
        if len(set(self.scales)) != len(self.scales):
            raise ValueError("Duplicate scales")
        if not _number(self.cost) or self.cost < 0:
            raise ValueError("Invalid per-edit cost")
        if self.balance is not None and (not _number(self.balance) or self.balance < 0):
            raise ValueError("Invalid cost limit")
        if any(not _number(v) or v < 0 for v in self.limits.values()):
            raise ValueError("Regression limits must be nonnegative")
        if any(not _number(v) for v in self.goals.values()):
            raise ValueError("Goals must be finite")

    def _history(self, root):
        for path in sorted(root.glob("*/session.json")):
            info = json.loads(path.read_text())
            if info["identity"] != self.identity or info["target"] != self.target:
                continue
            if info["baseline"]["metrics"] != self.baseline["metrics"]:
                continue
            yield from read_attempts(path.parent)

    def _weight(self, region):
        import torch

        try:
            weight = self.model.weights[region.tensor]
        except KeyError as error:
            raise ValueError("Unknown tensor. Inspect editable parameters.") from error
        floating = (torch.float16, torch.bfloat16, torch.float32, torch.float64)
        if weight.ndim != 2 or weight.layout != torch.strided or weight.dtype not in floating:
            raise ValueError("Inspect a dense floating-point matrix instead of packed weights")
        if type(region.start) is not int or type(region.stop) is not int:
            raise ValueError("Use integer row offsets")
        if not 0 <= region.start < region.stop <= weight.shape[0]:
            raise ValueError(f"Inspect rows within [0, {weight.shape[0]})")
        return weight

    def _assess(self):
        metrics = dict(self.evaluate())
        details = metrics.pop("details", None)
        required = {self.target, *self.goals, *self.limits}
        if not required <= metrics.keys() or not all(map(_number, metrics.values())):
            raise ValueError("Missing or non-finite public grade")
        return json.loads(json.dumps(dict(metrics=metrics, details=details), allow_nan=False))

    def _allowed(self, metrics):
        return all(
            metrics[key] >= self.baseline["metrics"][key] - limit
            for key, limit in self.limits.items()
        )

    def _goal(self, metrics):
        return bool(self.goals) and self._allowed(metrics) and all(
            metrics[key] >= threshold for key, threshold in self.goals.items()
        )

    def history(self, region=None):
        """Get matching prior and current attempts, optionally overlapping a region."""
        records = self._past + self.records
        if region is None:
            return records
        location = self._resolve(region)
        return [
            row for row in records
            if row["location"]["tensor"] == location.tensor
            and row["location"]["start"] < location.stop
            and row["location"]["stop"] > location.start
        ]

    def inspect(self):
        """Rank activity and historical target gains separately from overall scores."""
        suggestions = []
        for key, region in self.regions.items():
            location = asdict(region)
            matches = [
                r for r in self._past + self.records
                if r["status"] == "completed" and r["location"] == location
                and self._allowed(r["metrics"]) and r["scale"] in self.scales
            ]
            best = max(matches, key=lambda r: r["delta"], default=None)
            gain = best["delta"] if best else None
            scale = best["scale"] if best and gain > 0 else None
            suggestions.append(Suggestion(key, region, self.activity.get(region), scale,
                                          best["id"] if best else None, gain))

        return sorted(suggestions, key=lambda s: (s.scale is not None, s.gain or 0,
                                                  s.activity or 0), reverse=True)

    def _resolve(self, key):
        if key not in self.regions:
            raise ValueError("Unknown or expired region ID. Run inspect again.")
        return self.regions[key]

    def _stop(self):
        if self._broken or self._busy:
            raise RuntimeError("Session unavailable. Check rollback and session ownership.")
        if self.cancelled():
            return "cancelled"
        if self.remaining == 0 or self.balance is not None and self.balance < self.cost:
            return "budget"
        return ""

    def _apply(self, weight, region, scale):
        import torch

        original = weight.clone()
        try:
            rows = weight[region.start:region.stop]
            rows.mul_(scale)
            if not torch.isfinite(rows).all() or torch.equal(rows, original[region.start:region.stop]):
                raise ValueError("Scale produced non-finite weights or no change")
            return self._assess()
        finally:
            self._broken = True
            weight.copy_(original)
            current = self._weight(region)
            if not torch.equal(
                current.contiguous().view(torch.uint8), original.contiguous().view(torch.uint8),
            ):
                raise RuntimeError("Parent rollback failed")
            self._broken = False

    def try_edit(self, region, *, scale):
        location = self._resolve(region)
        if not _number(scale) or scale not in self.scales:
            raise ValueError(f"Choose an approved scale from {self.scales}")
        reason = self._stop()
        if reason:
            raise RuntimeError(reason)

        weight = self._weight(location)
        number = len(self.records) + 1
        row = dict(
            id=f"{self.id}/{number}", region=region, location=asdict(location),
            scale=scale, parent=self.identity, status="outcome_unknown",
        )
        _write(self.folder / f"start-{number}.json", row)
        self.remaining -= 1
        if self.balance is not None:
            self.balance -= self.cost
        self._busy = True
        try:
            assessment = self._apply(weight, location, scale)
            metrics = assessment["metrics"]
            delta = metrics[self.target] - self.baseline["metrics"][self.target]
            row.update(assessment, status="completed", delta=delta, allowed=self._allowed(metrics))
        except BaseException as error:
            row.update(status="failed", error=type(error).__name__)
            raise
        finally:
            row["restored"] = not self._broken
            self.records.append(row)
            _write(self.folder / f"attempt-{number}.json", row)
            self._busy = False
        return row

    def probe(self, region, *, max_attempts=2):
        """Try approved scales on one region. Return advice without launching refinement."""
        self._resolve(region)
        return self._batch(region, _count(max_attempts), ())

    def refine(self, result, *, max_attempts):
        """Opt into further probes across the supplied regions."""
        if result.session != self.id or not result.attempts:
            raise ValueError("Use an evaluated probe from this session")
        return self._batch(result.region, _count(max_attempts), result.attempts)

    def _plan(self, region, previous):
        choices = self.inspect()
        if not previous:
            choices = [item for item in choices if item.id == region]
        seen = {(r["region"], r["scale"]) for r in previous}
        plans = []
        for item in choices:
            scales = self.scales
            if item.scale is not None:
                scales = sorted(scales, key=lambda value: abs(value - item.scale))
            plans.append([(item.id, s) for s in scales if (item.id, s) not in seen])
        # Give untried regions a turn before revisiting the same rows.
        if not any(row["allowed"] and row["delta"] > 0 for row in previous):
            plans.sort(key=len, reverse=True)
        return [plan[i] for i in range(len(self.scales)) for plan in plans if i < len(plan)]

    def _batch(self, region, count, previous):
        records = list(previous)
        plan = self._plan(region, previous)
        evidence = ""
        reason = "scope exhausted"
        while True:
            last = records[-1] if records else self.baseline
            if self._goal(last["metrics"]):
                reason = "goal"
                break
            evidence = _plateau(records, self.target)
            if evidence:
                reason = "plateau"
                break
            reason = self._stop()
            if reason or not plan or len(records) >= len(previous) + count:
                reason = reason or ("batch limit" if plan else "scope exhausted")
                break
            key, scale = plan.pop(0)
            records.append(self.try_edit(key, scale=scale))
            if previous:
                plan = self._plan(region, records)

        advice = self._recommend(records, reason)
        return Batch(
            self.id, region, tuple(records), reason, advice, self.remaining, tuple(plan), evidence,
        )

    def _recommend(self, records, reason):
        if reason == "goal":
            return "Public goal met. Review before selection."
        if reason == "plateau":
            return self.hypothesis or (
                f"Hypothesis: a different region may improve {self.target}. "
                "Inspect contrasting cases and test a new region against the same baseline."
            )
        valid = [r for r in records if r["allowed"] and r["delta"] > 0]
        if not valid:
            return f"No verified gain in {self.target}. Inspect other regions."
        best = max(valid, key=lambda row: row["delta"])
        return (f'{best["id"]} improved {self.target} by {best["delta"]:+g}. '
                f'Try nearby scales around {best["scale"]:g}.')

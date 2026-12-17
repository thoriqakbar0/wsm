"""Single-owner comparison session for trusted, read-only public evaluators."""

from contextlib import contextmanager, ExitStack
from dataclasses import asdict, dataclass
from hashlib import sha256
import os
import json
import re
from math import isfinite
from pathlib import Path
from statistics import median
from time import perf_counter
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


def _bytes(row):
    import torch

    return row.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes()


def _number(value):
    return type(value) in (float, int) and isfinite(value)


def _write(path, record):
    _write_once(path, json.dumps(record, ensure_ascii=False, allow_nan=False).encode())


def _write_once(path, data):
    """Make a complete file visible without overwriting an existing journal entry."""
    temporary = path.with_name("." + uuid4().hex)
    try:
        temporary.write_bytes(data)
        os.link(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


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
    values = [row["metrics"][target] for row in recent]
    return plateau_evidence(values, regions, scales)


def plateau_evidence(values, regions, scales):
    """Apply the four-attempt rule to one comparable window."""
    if len(values) != 4 or min(len(set(regions)), len(set(scales))) < 2:
        return ""
    center = median(values)
    variation = median(abs(value - center) for value in values)
    gain = max(values[2:]) - max(values[:2])
    if gain > variation:
        return ""
    return (f"Last 4 attempts across {len(regions)} regions and {len(scales)} scales, "
            f"best change {gain:+g}, median absolute deviation {variation:g}")


class ActivationCapture:
    """One supported site per module visit at the final position of each forward."""

    def __init__(self, mode, budget, batch, width, visits, steps):
        if mode not in {"auto", "full", "replay"}:
            raise ValueError("Use capture auto, full or replay")
        items = batch * visits * steps
        size = {"auto": 4, "full": 4 * width, "replay": 0}[mode] * items
        if min(batch, width, visits, steps) < 1 or budget < 0:
            raise ValueError("Invalid capture dimensions or budget")
        self.mode, self.reason = mode, ""
        if size > budget:
            if mode == "full":
                raise ValueError(f"Full capture needs up to {size} bytes. Use auto or replay.")
            self.mode, self.reason, size = "replay", "summary exceeds memory limit", 0
        self.size, self.data = size, {}
        self.budget = budget
        self.used = 0

    def _save(self, key, value):
        if self.mode == "auto":
            value = value.float().norm(dim=-1)
        self.used += value.numel() * value.element_size()
        if self.used > self.budget:
            raise ValueError("Capture exceeded memory budget")
        self.data[key] = value.clone()

    def _begin(self, *args):
        self._step += 1
        self._visits.clear()

    def _observer(self, name, positions, patch):
        def hook(module, inputs, output):
            key = self._step, name, self._visits.get(name, 0)
            self._visits[name] = key[2] + 1
            if patch and key == patch[0]:
                changed = output.clone()
                changed[patch[1], -1] = patch[2].to(output)
                self.patched = True
                return changed
            if self.mode == "replay" or positions is not None and self._step not in positions:
                return
            value = inputs[0] if name == "head" else output
            self._save(key, value[:, -1].detach())
        return hook

    @contextmanager
    def watch(self, model, modules, *, positions=None, patch=None):
        """Use 'head' for the output projection input. Other sites capture module outputs."""
        self._step, self._visits = -1, {}
        self.used, self.patched = 0, False
        self.data.clear()
        with ExitStack() as stack:
            stack.callback(model.register_forward_pre_hook(self._begin).remove)
            for name, module in modules.items():
                hook = self._observer(name, positions, patch)
                stack.callback(module.register_forward_hook(hook).remove)
            yield self
        if patch and not self.patched:
            raise ValueError("Requested intervention position was never reached")


def token_update(state, gap, *, control=None, margin=1.0, factor=1.0, max_shift=16.0):
    """Estimate a bounded row delta in raw output score units at this prefix."""
    import torch

    if not all(map(_number, (gap, margin, factor, max_shift))) or min(factor, max_shift) <= 0:
        raise ValueError("Expected finite scores and positive bounds")
    state = state.detach().float()
    direction = state
    if control is not None:
        reference = control.detach().float()
        norm = reference.dot(reference)
        if not torch.isfinite(norm) or norm <= 1e-8:
            raise ValueError("Missing control direction")
        # Remove the component along the control to preserve its raw score.
        direction = state - reference * (reference.dot(state) / norm)
        if direction.norm() <= 1e-5 * state.norm():
            raise ValueError("Indistinguishable control state")
    sensitivity = float(torch.dot(direction, state))
    if not isfinite(sensitivity) or sensitivity <= 1e-8:
        raise ValueError("No usable positive sensitivity for this contrast")
    shift = min(max_shift, max(0., gap + margin) * factor)
    strength = shift / sensitivity
    return direction * strength, dict(
        gap=gap, sensitivity=sensitivity, strength=strength, shift=shift,
        direction="context" if control is None else "contrast",
    )


class EditSession:
    """Compare row-scale edits against the model passed at construction.

    evaluate() returns higher-is-better public metrics and optional JSON 'details'.
    identity must identify the model, parent, task and evaluation settings together.
    The caller owns the model exclusively for the session lifetime.
    """

    def __init__(
        self, model, evaluate, regions, *, identity, history, target, attempts,
        scales=(1.01, 0.99, 1.02, 0.98), goals=None, limits=None, activity=None,
        cost_limit=None, cost_per_edit=1, cancelled=None, hypothesis="", storage_bytes=1024**3,
        checkpoint_every=None, checkpoint_ms=None, legacy_identity=None,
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
        self._legacy = legacy_identity
        self._origins = {}
        self.records = []
        self._output = None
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

        self.storage_bytes = _count(storage_bytes)
        if checkpoint_ms is not None and (not _number(checkpoint_ms) or checkpoint_ms < 0):
            raise ValueError("Use a nonnegative checkpoint threshold in milliseconds")
        self.checkpoint_ms = checkpoint_ms
        self.checkpoint_every = None if checkpoint_every is None else _count(checkpoint_every)

        self.store = root / "rows"
        self.names = root / "checkpoints" / sha256(identity.encode()).hexdigest()
        for directory in (self.store, self.names):
            directory.mkdir(mode=0o700, parents=True, exist_ok=True)

        self.state = {}
        self.originals = {}
        self.parent, self.current = identity, self.baseline

        self._past = list(self._history(root))
        if self._legacy:
            old = root / "checkpoints" / sha256(self._legacy.encode()).hexdigest()
            self._copy_names(old)
        self.folder = root / self.id
        self.folder.mkdir(mode=0o700)
        _write(self.folder / "session.json", dict(
            identity=identity, target=target, baseline=self.baseline, attempts=attempts,
            goals=self.goals, limits=self.limits, scales=self.scales, cost_limit=cost_limit,
            cost_per_edit=cost_per_edit, hypothesis=hypothesis,
            checkpoint_every=checkpoint_every, checkpoint_ms=checkpoint_ms, storage_bytes=storage_bytes,
            regions={key: asdict(value) for key, value in self.regions.items()},
        ))

    def storage(self):
        """Report the shared deduplicated row payload budget, excluding journals."""
        used = sum(p.stat().st_size for p in self.store.glob("*"))
        return dict(used=used, limit=self.storage_bytes,
                    checkpoints=len(list(self.names.glob("*.json"))),
                    automatic=sum(bool(r.get("checkpoint")) for r in self.history()))

    def _retain(self, tensor, indices, before, after):
        state = dict(self.state)
        blobs = {}

        for i, old, new in zip(indices, before.cpu(), after.cpu(), strict=True):
            key = (tensor, i)
            data = _bytes(new)
            digest = sha256(data).hexdigest()
            source = self.originals.get(key, old)
            state[key] = dict(tensor=tensor, index=i, dtype=str(new.dtype), shape=list(new.shape),
                              original=sha256(_bytes(source)).hexdigest(), digest=digest)
            blobs[digest] = data

        entries = [state[key] for key in sorted(state)]
        needed = sum(len(data) for name, data in blobs.items() if not (self.store / name).exists())
        shortfall = self.storage()["used"] + needed - self.storage_bytes
        if shortfall > 0:
            return dict(recovery_error=f"Recovery storage shortfall {shortfall} bytes")
        for name, data in blobs.items():
            path = self.store / name
            if not path.exists():
                _write_once(path, data)
            if path.read_bytes() != data:
                raise ValueError("Corrupt recovery payload")
        result = dict(patch=entries, result_id=self._digest(entries))
        self._auto_checkpoint(result)
        return result

    def _auto_checkpoint(self, result):
        """Pack a sparse snapshot for one-read recovery when row replays get expensive."""
        entries = result["patch"]
        start = perf_counter()
        blocks = [(self.store / e["digest"]).read_bytes() for e in entries]
        result["read_ms"] = (perf_counter() - start) * 1000
        if any(sha256(b).hexdigest() != e["digest"] for b, e in zip(blocks, entries, strict=True)):
            raise ValueError("Corrupt parent recovery row")

        if self.checkpoint_every and (len(self.records) + 1) % self.checkpoint_every == 0:
            trigger = "interval"
        elif self.checkpoint_ms is not None and result["read_ms"] >= self.checkpoint_ms:
            trigger = "adaptive"
        else:
            return

        data = b"".join(blocks)
        path = self.store / ("snapshot-" + result["result_id"])
        if not path.exists():
            shortfall = self.storage()["used"] + len(data) - self.storage_bytes
            if shortfall > 0:
                result["checkpoint_error"] = f"Checkpoint shortfall {shortfall} bytes"
                return
            _write_once(path, data)
        if path.read_bytes() != data:
            raise ValueError("Corrupt packed checkpoint")
        result["checkpoint"] = trigger

    def _digest(self, entries, identity=None):
        payload = json.dumps([identity or self.identity, entries], sort_keys=True)
        return sha256(payload.encode()).hexdigest()

    def _lookup(self, ref):
        if ref.isdecimal():
            ref = f"{self.id}/{ref}"
        if re.fullmatch(r"[a-zA-Z][\w.-]*", ref):
            path = self.names / (ref + ".json")
            if path.exists():
                ref = json.loads(path.read_text())["attempt"]
        row = next((r for r in self.history() if r["id"] == ref), None)
        if not row or row["status"] != "completed" or not row.get("patch"):
            raise ValueError("No verified recovery data for this attempt. Check history.")
        if self._digest(row["patch"], self._origins.get(ref)) != row["result_id"]:
            raise ValueError("Invalid recovery manifest")
        return row

    def _values(self, row):
        entries = row["patch"]
        path = self.store / ("snapshot-" + row["result_id"])
        packed = path.read_bytes() if path.exists() else b""
        offset = 0
        values = {}
        for entry in entries:
            key = entry["tensor"], entry["index"]
            weight = self._weight(Region(key[0], key[1], key[1] + 1))
            size = weight.shape[1] * weight.element_size()
            block = packed[offset:offset + size]
            values[key] = self._load_row(entry, block)
            offset += size
        return values

    def _load_row(self, entry, block):
        import torch

        name, index = entry["tensor"], entry["index"]
        if name != self._output and not any(
            r.tensor == name and r.start <= index < r.stop for r in self.regions.values()
        ):
            raise ValueError("Recovery outside approved regions")

        weight = self._weight(Region(name, index, index + 1))[index]
        original = self.originals.get((name, index), weight)
        if (str(weight.dtype) != entry["dtype"] or list(weight.shape) != entry["shape"]
                or sha256(_bytes(original)).hexdigest() != entry["original"]):
            raise ValueError("Original recovery row mismatch")

        digest = entry["digest"]
        if not re.fullmatch("[0-9a-f]{64}", digest):
            raise ValueError("Invalid recovery digest")
        data = block
        if sha256(block).hexdigest() != digest:
            data = (self.store / digest).read_bytes()
        if sha256(data).hexdigest() != digest or len(data) != weight.numel() * weight.element_size():
            raise ValueError("Corrupt recovery row")
        return torch.frombuffer(bytearray(data), dtype=weight.dtype).to(weight.device)

    def checkpoint(self, name):
        """Protect a verified parent under a persistent, non-overwriting name."""
        if not self.state or name == "original" or not re.fullmatch(r"[a-zA-Z][\w.-]*", name):
            raise ValueError("Use an edited parent and a unique checkpoint name starting with a letter")
        self._values(self._lookup(self.parent))
        _write(self.names / (name + ".json"), dict(attempt=self.parent))

    def use(self, ref):
        """Switch to a verified sparse snapshot without spending a trial."""
        if self._busy or self._broken:
            raise RuntimeError("Unavailable during editing or after rollback failure")
        row = self._lookup(ref) if ref != "original" else None
        entries = row["patch"] if row else []
        state = {(e["tensor"], e["index"]): e for e in entries}
        values = self._values(row) if row else {}
        originals = {}
        for key in state:
            name, i = key
            originals[key] = self.originals.get(key, self.model.weights[name][i].clone())
        self._switch({**self.originals, **values})
        self.state, self.originals = state, originals
        self.parent = row["id"] if row else self.identity
        self.current = row or self.baseline
        return self.current

    def _switch(self, values):
        saved = {key: self.model.weights[key[0]][key[1]].clone() for key in values}
        try:
            self._copy_rows(values)
        except BaseException:
            self._broken = True
            self._copy_rows(saved)
            self._broken = False
            raise

    def _copy_rows(self, values):
        for (name, i), value in values.items():
            row = self.model.weights[name][i]
            row.copy_(value)
            if _bytes(row) != _bytes(value):
                raise RuntimeError("Recovery verification failed")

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

    def _copy_names(self, old):
        for path in old.glob("*.json"):
            dest = self.names / path.name
            if not dest.exists():
                _write(dest, json.loads(path.read_text()))

    def _history(self, root):
        for path in sorted(root.glob("*/session.json")):
            info = json.loads(path.read_text())
            if not info["identity"] or info["identity"] not in (self.identity, self._legacy):
                continue
            if info["target"] != self.target:
                continue
            if info["baseline"]["metrics"] != self.baseline["metrics"]:
                continue
            for attempt in read_attempts(path.parent):
                self._origins[attempt["id"]] = info["identity"]
                yield attempt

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
            if "location" in row and row["location"]["tensor"] == location.tensor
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
                if r["parent"] == self.parent and r["status"] == "completed"
                and r.get("location") == location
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

    def stop_reason(self):
        """Check cancellation and the shared budget before preparing a trial."""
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
            result = self._assess()
            indices = range(region.start, region.stop)
            result.update(self._retain(region.tensor, indices, original[region.start:region.stop], rows))
            return result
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
        weight = self._weight(location)
        fields = dict(region=region, location=asdict(location), scale=scale)
        return self._attempt(fields, lambda: self._apply(weight, location, scale))

    def allow_output(self, tensor):
        """Opt into additive row edits on one explicit dense projection."""
        self._weight(Region(tensor, 0, 1))
        if self._output is not None and tensor != self._output:
            raise ValueError("Output projection already bound")
        self._output = tensor

    def try_rows(self, updates, evidence, *, measure=None, kind="vocab"):
        """Try one sparse output edit under the same budget as region probes."""
        import torch

        if not self._output or not updates:
            raise ValueError("Bind a projection and provide output rows")
        region = Region(self._output, 0, 1)
        weight = self._weight(region)
        for index, delta in updates.items():
            if type(index) is not int or not 0 <= index < weight.shape[0]:
                raise ValueError("Output row outside vocabulary")
            if not isinstance(delta, torch.Tensor) or delta.shape != weight[index].shape:
                raise ValueError("Expected a vector matching each output row")
        indices = sorted(updates)
        original = weight[indices]
        deltas = torch.stack([updates[i].detach().to(weight.device).float() for i in indices])
        proposed = (original.float() + deltas).to(weight.dtype)
        if not torch.isfinite(proposed).all() or torch.equal(original, proposed):
            raise ValueError("Non-finite or unchanged output rows")
        fields = dict(kind=kind, tensor=self._output, rows=indices,
                      evidence=json.loads(json.dumps(evidence, allow_nan=False)))

        def trial():
            try:
                weight[indices] = proposed
                assessment = self._assess()
                if measure is not None:
                    measure(assessment["details"])
                    json.dumps(assessment, allow_nan=False)
                assessment.update(self._retain(region.tensor, indices, original, weight[indices]))
                return assessment
            finally:
                self._restore_rows(region, weight, indices, original)

        return self._attempt(fields, trial)

    def _restore_rows(self, region, weight, indices, original):
        import torch

        self._broken = True
        weight[indices] = original
        current = self._weight(region)[indices]
        if not torch.equal(current.view(torch.uint8), original.view(torch.uint8)):
            raise RuntimeError("Output rollback failed")
        self._broken = False

    def _attempt(self, fields, trial):
        reason = self.stop_reason()
        if reason:
            raise RuntimeError(reason)
        number = len(self.records) + 1
        row = dict(id=f"{self.id}/{number}", parent=self.parent, status="outcome_unknown", **fields)
        _write(self.folder / f"start-{number}.json", row)
        self.remaining -= 1
        if self.balance is not None:
            self.balance -= self.cost
        self._busy = True
        try:
            assessment = trial()
            metrics = assessment["metrics"]
            delta = metrics[self.target] - self.current["metrics"][self.target]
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
        if (result.session != self.id or not result.attempts
                or result.attempts[0]["parent"] != self.parent):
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
            last = records[-1] if records else self.current
            if self._goal(last["metrics"]):
                reason = "goal"
                break
            evidence = _plateau(records, self.target)
            if evidence:
                reason = "plateau"
                break
            reason = self.stop_reason()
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

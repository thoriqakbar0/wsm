"""Resolve local session settings without importing inference libraries."""

from dataclasses import dataclass
import json
import math
from pathlib import Path
import tomllib


@dataclass(frozen=True)
class Settings:
    base: Path
    judge: Path | None
    history: Path
    adapter: str
    sources: dict
    attempts: int = 1
    regions: int = 5
    capture: str = "auto"
    capture_mib: int = 128
    trace_passes: int = 6
    storage_mib: int = 1024
    checkpoint_every: int | None = None
    checkpoint_ms: float | None = None
    legacy_scripts: Path | None = None


def _snapshot(path, name):
    directory = Path(path).expanduser().resolve()
    if not (directory / "config.json").is_file():
        raise ValueError(f"Missing {name} config.json in {directory}. Supply a local {name} path.")
    return directory


def _judge(path):
    config = json.loads((path / "config.json").read_text())
    return config.get("model_type") == "qwen3" and config.get("hidden_size") == 2560


def _discover_judge(base):
    paths = {path.resolve() for path in (base.parent / "judge", Path("judge"))}
    matches = [p for p in paths - {base} if (p / "config.json").is_file() and _judge(p)]
    if len(matches) > 1:
        raise ValueError(f"Multiple local judges {sorted(map(str, matches))}. Specify judge explicitly.")
    return next(iter(matches), None)


def resolve(model=None, **overrides):
    project = Path("wsm.toml")
    values = tomllib.loads(project.read_text()) if project.is_file() else {}
    sources = dict.fromkeys(values, "wsm.toml")
    for key, value in dict(overrides, model=model).items():
        if value is not None:
            values[key] = value
            sources[key] = "argument"

    if not values.get("model"):
        raise ValueError("Supply a local model path or set model in wsm.toml")
    base = _snapshot(values.pop("model"), "model")
    kind = json.loads((base / "config.json").read_text()).get("model_type")
    if kind != "inkling2_loop" or values.pop("adapter", "inkling") != "inkling":
        raise ValueError(f"Unsupported model type or adapter for {kind}. Expected Inkling Small.")
    sources.setdefault("adapter", "discovery")
    judge = values.pop("judge", None)
    if judge is None:
        judge = _discover_judge(base)
    if judge is not None:
        judge = _snapshot(judge, "judge")
        if not _judge(judge):
            raise ValueError("Incompatible judge. Supply a local Qwen3 4B Instruct snapshot.")
    sources.setdefault("judge", "discovery")
    history = Path(values.pop("history", ".wsm/history")).expanduser().resolve()
    sources.setdefault("history", "default")
    unknown = values.keys() - (Settings.__annotations__.keys() - {"base", "sources"})
    if unknown:
        raise ValueError(f"Unknown session settings {sorted(unknown)}")
    if "legacy_scripts" in values:
        values["legacy_scripts"] = Path(values["legacy_scripts"]).resolve()
    args = Settings(base, judge, history, "inkling", sources, **values)
    if args.capture not in ("auto", "full", "replay"):
        raise ValueError("Use capture auto, full or replay")
    for key in ("attempts", "regions", "storage_mib", "trace_passes", "capture_mib"):
        value = getattr(args, key)
        minimum = 0 if key in ("trace_passes", "capture_mib") else 1
        if type(value) is not int or value < minimum:
            raise ValueError(f"{key} must be an integer >= {minimum}")
    interval = args.checkpoint_every
    if interval is not None and (type(interval) is not int or interval < 1):
        raise ValueError("Use a positive checkpoint interval")
    ms = args.checkpoint_ms
    if ms is not None and (type(ms) not in (int, float) or not math.isfinite(ms) or ms < 0):
        raise ValueError("Use a nonnegative checkpoint threshold")
    return args


def open_model(model=None, **settings):
    """Open a local model by convention. Load inference dependencies on first use."""
    from .workspace import Workspace
    return Workspace(resolve(model, **settings))

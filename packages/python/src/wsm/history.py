"""Versioned Inkling history identity and verified links to pre-migration journals."""

import hashlib
import json
from pathlib import Path

from .comparison import _write

LEGACY = {
    "packed": "0b4b0d5de980246480ee2e596738f0d4f26b0c5d56227b3c21efa01007acc40a",
    "probe": "7f807bd8eb94b59831f8af616f4e8048bf301fb1191fc7d5c60c339f57dac37a",
    "judge": "ff548291db8c73cda9ae020de6933ef25e5d7f14ea995e25f039e2d25405a2de",
    "gepa": "78d55d49d051e8f29e9feb8b119c06922c5259d16a9b7269139945960d0fc324",
}


def fingerprint(folder):
    digest = hashlib.sha256()
    for path in sorted(folder.iterdir()):
        if path.suffix in (".safetensors", ".json", ".jinja"):
            with path.open("rb") as stream:
                digest.update(path.name.encode())
                digest.update(hashlib.file_digest(stream, "sha256").digest())
    return digest.hexdigest()


def identities(args, cases):
    digest = hashlib.sha256()
    digest.update(fingerprint(args.base).encode())
    if args.judge:
        digest.update(fingerprint(args.judge).encode())
    digest.update(cases.read_bytes())
    legacy = digest.copy()
    # Bump when generation or grading semantics change, independent of file layout.
    digest.update(b"inkling-small/greedy-96/v1")
    digest.update(b"local-judge/v1" if args.judge else b"deterministic/v1")
    current = digest.hexdigest()
    link = args.history / f"migration-{current}.json"
    if link.exists():
        record = json.loads(link.read_text())
        if record.get("identity") != current or not record.get("legacy"):
            raise ValueError("Invalid legacy history link")
        return current, record["legacy"]

    source = args.legacy_scripts or args.history / "legacy-source"
    if not source.is_dir() or not args.judge:
        if args.legacy_scripts:
            raise ValueError("Supply the original script directory and judge for legacy history")
        return current, None

    previous = legacy_digest(source, legacy)
    records = args.history.glob("*/session.json")
    if not any(json.loads(p.read_text()).get("identity") == previous for p in records):
        raise ValueError("Legacy model, judge or evaluation inputs do not match this history")
    _write(link, dict(legacy=previous, identity=current))
    return current, previous


def legacy_digest(source, legacy):
    for name, expected in LEGACY.items():
        data = (source / f"inkling_{name}.py").read_bytes()
        if hashlib.sha256(data).hexdigest() != expected:
            raise ValueError(f"Unrecognized legacy {name} source. Original history preserved.")
        legacy.update(data)
    return legacy.hexdigest()

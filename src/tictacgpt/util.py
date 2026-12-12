from __future__ import annotations

import contextlib
import datetime as dt
import fcntl
import hashlib
import json
import os
from pathlib import Path
import tempfile

ROOT = Path(__file__).resolve().parents[2]


def path(value):
    p = Path(value)
    return p if p.is_absolute() else ROOT / p


def now():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def digest(filename):
    h = hashlib.sha256()
    with open(filename, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def object_hash(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def source_hash():
    files = sorted((ROOT / "src").rglob("*.py")) + sorted((ROOT / "configs").glob("*.yaml"))
    return object_hash({str(f.relative_to(ROOT)): digest(f) for f in files})


def compatible_source(previous):
    """Accept only a recorded, verified non-training amendment, never arbitrary drift."""
    current=source_hash()
    if previous==current:return True
    file=ROOT/"results/source_amendments.json"
    if not file.exists():return False
    for amendment in read_json(file):
        if amendment["from"]==previous and amendment["to"]==current:
            return all(digest(ROOT/p)==h for p,h in amendment["unchanged_training_files"].items())
    return False


def atomic_json(filename, obj):
    filename = path(filename)
    filename.parent.mkdir(parents=True, exist_ok=True)
    # JSON has no infinity: store an explicit, portable string instead.
    def sanitize(x):
        import math
        if isinstance(x, float) and not math.isfinite(x):
            return "Infinity" if x > 0 else "-Infinity" if x < 0 else "NaN"
        if isinstance(x, dict):
            return {str(k): sanitize(v) for k, v in x.items()}
        if isinstance(x, (list, tuple)):
            return [sanitize(v) for v in x]
        return x
    atomic_text(filename, json.dumps(sanitize(obj), indent=2, sort_keys=True) + "\n")


def atomic_text(filename, text):
    filename = path(filename)
    filename.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=filename.name + ".", dir=filename.parent)
    try:
        with os.fdopen(fd, "w") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, filename)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def read_json(filename):
    return json.loads(path(filename).read_text())


def append_jsonl(filename, obj):
    filename = path(filename)
    filename.parent.mkdir(parents=True, exist_ok=True)
    with filename.open("a") as f:
        f.write(json.dumps(obj, sort_keys=True) + "\n")
        f.flush()


def config(filename="configs/main.yaml"):
    import yaml
    return yaml.safe_load(path(filename).read_text())


@contextlib.contextmanager
def lock(filename):
    filename = path(filename)
    filename.parent.mkdir(parents=True, exist_ok=True)
    with filename.open("a+") as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f"Another process holds {filename}") from exc
        f.seek(0)
        f.truncate()
        f.write(str(os.getpid()))
        f.flush()
        try:
            yield
        finally:
            fcntl.flock(f, fcntl.LOCK_UN)


def status(stage, **extra):
    state = {"stage": stage, "pid": os.getpid(), "updated_at": now(), **extra}
    atomic_json("runs/status.json", state)
    lines = ["# Execution status", "", f"Updated: {state['updated_at']}", f"\nStage: **{stage}**", f"\nPID: {os.getpid()}"]
    lines += [f"\n- {k}: `{v}`" for k, v in extra.items()]
    lines += ["", "A recorded PID is historical unless its process and heartbeat are still live.", "", "Resume: `.venv/bin/python -m tictacgpt run-all --config configs/main.yaml --resume`", ""]
    atomic_text("docs/STATUS.md", "\n".join(lines))

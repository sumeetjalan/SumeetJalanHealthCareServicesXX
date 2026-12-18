"""Minimal append-only telemetry store (JSONL). Written by the Observability/SRE agents (Phase 3),
read by the mcp-telemetry-store server and the dashboard. Cosmos-backed in azure mode (Phase 4)."""
from __future__ import annotations

import json
import os
import threading
from collections import deque
import time
from pathlib import Path

from src.config import settings

_lock = threading.Lock()
MAX_BYTES = 20 * 1024 * 1024


def _file(kind: str) -> Path:
    d = Path(settings.telemetry_dir)
    d.mkdir(parents=True, exist_ok=True)
    return d / f"{kind}.jsonl"


def append(kind: str, record: dict) -> dict:
    rec = {"ts": round(time.time(), 3), **record}
    p = _file(kind)
    with _lock:
        if p.exists() and p.stat().st_size > MAX_BYTES:       # simple rotation: keep one previous generation
            os.replace(p, p.with_suffix(".jsonl.1"))
        with p.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, default=str) + "\n")
    return rec


def read(kind: str, limit: int = 100) -> list[dict]:
    p = _file(kind)
    if limit <= 0 or not p.exists():
        return []
    with _lock, p.open(encoding="utf-8") as f:
        lines = list(deque(f, maxlen=limit))                    # streams the file; never holds it all in memory
    out = []
    for l in lines:
        try:
            out.append(json.loads(l))
        except json.JSONDecodeError:                 # partially written line from another process
            continue
    return out

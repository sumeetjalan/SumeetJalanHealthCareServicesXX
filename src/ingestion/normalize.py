"""Step 3: canonical medical entity resolution.

Maps brand names, generics, RxNorm and ICD-10 codes to a single node ID.
The alias table is seeded from data/seed/terminology.json (also served by the
mcp-clinical-terminology server).
"""
from __future__ import annotations

import difflib
import json
import re
from functools import lru_cache
from pathlib import Path

from src.config import settings


def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()


class Terminology:
    def __init__(self, entries: list[dict]):
        self.entries = {e["id"]: e for e in entries}
        self.alias: dict[str, str] = {}
        for e in entries:
            for a in [e["name"], *e.get("aliases", []), *e.get("codes", [])]:
                self.alias[_norm(a)] = e["id"]

    def resolve(self, text: str, fuzzy_cutoff: float = 0.88) -> str | None:
        key = _norm(text)
        if key in self.alias:
            return self.alias[key]
        m = difflib.get_close_matches(key, self.alias.keys(), n=1, cutoff=fuzzy_cutoff)
        return self.alias[m[0]] if m else None

    def find_in_text(self, text: str) -> list[str]:
        """All canonical IDs whose name/alias/code appears in text (longest-first)."""
        t = f" {_norm(text)} "
        found = []
        for a in sorted(self.alias, key=len, reverse=True):
            if len(a) > 2 and f" {a} " in t and self.alias[a] not in found:
                found.append(self.alias[a])
        return found

    def lookup(self, id_: str) -> dict | None:
        return self.entries.get(id_)


@lru_cache(maxsize=1)
def get_terminology() -> Terminology:
    path = Path(settings.data_dir) / "terminology.json"
    return Terminology(json.loads(path.read_text()))

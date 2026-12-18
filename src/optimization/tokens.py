"""Token accounting: baseline (unpruned, uncached) vs. optimized prompt tokens, with exact % logged."""
from __future__ import annotations

import logging
import threading
from dataclasses import dataclass, field

from src.ingestion.chunk import count_tokens

log = logging.getLogger("tokens")


def count(text: str) -> int:
    return count_tokens(text)


def reduction_pct(baseline: int, optimized: int) -> float:
    return round(100.0 * (baseline - optimized) / baseline, 2) if baseline > 0 else 0.0


@dataclass
class TokenLedger:
    """Aggregates per-query records. `by_source` separates pruning savings from cache savings."""
    records: list[dict] = field(default_factory=list)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def record(self, baseline: int, optimized: int, source: str) -> dict:
        rec = {"baseline_tokens": baseline, "optimized_tokens": optimized, "source": source,
               "reduction_pct": reduction_pct(baseline, optimized)}
        with self._lock:
            self.records.append(rec)
        log.info("token_usage %s", rec)
        return rec

    def summary(self) -> dict:
        with self._lock:
            recs = list(self.records)
        out = {"queries": len(recs)}
        for name, rs in (("overall", recs), *((s, [r for r in recs if r["source"] == s]) for s in ("pruning", "cache"))):
            b, o = sum(r["baseline_tokens"] for r in rs), sum(r["optimized_tokens"] for r in rs)
            out[name] = {"queries": len(rs), "baseline_tokens": b, "optimized_tokens": o,
                         "reduction_pct": reduction_pct(b, o)}
        return out

    def reset(self) -> None:
        with self._lock:
            self.records.clear()


ledger = TokenLedger()

"""Observability agent: asynchronous post-execution telemetry node.

Builds one structured JSON trace per request (stage latency, token burn, cache hit ratio, rolling faithfulness and
recall *proxy*) and writes it off the request path via a single background worker. The worker also feeds the SRE
agent, so health decisions never add latency to a user request. `kpi_snapshot()` reports the 6 mandatory KPIs.
"""
from __future__ import annotations

import hashlib
import json
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from src import telemetry
from src.agents import rca
from src.agents.sre import sre
from src.optimization import cache as cachemod
from src.optimization.tokens import ledger

_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="observability")
_lock = threading.Lock()
_faith: deque[float] = deque(maxlen=100)
_recall: deque[float] = deque(maxlen=100)
sre.on_alert = rca.trigger


def entity_coverage(state: dict) -> float | None:
    """Recall PROXY (no gold labels online): share of canonical entities mentioned in the query that appear in
    the retrieved subgraph. Offline Recall@K against labelled queries is measured by tests/eval."""
    ents = {e["id"] for e in state.get("mcp_entities", [])}
    if not ents:
        return None
    got = {x for e in state.get("edges", []) for x in (e["source"], e["target"])}
    return round(len(ents & got) / len(ents), 4)


def build_trace(state: dict) -> dict:
    tok = state.get("tokens") or {}
    total = round((time.perf_counter() - state["t0"]) * 1000, 2) if state.get("t0") else sum(state.get("stages", {}).values())
    return {"query_id": hashlib.sha256(state["query"].encode()).hexdigest()[:12],   # never the raw (possibly PHI) text
            "tenant": state["tenant"], "total_ms": total, "stages": state.get("stages", {}),
            "tokens": tok, "cache_hit": bool(state.get("cache_hit")), "subgraph_cache_hit": bool(state.get("subgraph_cache_hit")),
            "faithfulness": state.get("faithfulness"), "entity_coverage": entity_coverage(state),
            "hops": state.get("hops"), "n_seeds": len(state.get("seeds", [])), "n_edges": len(state.get("edges", [])),
            "retries": state.get("retries", 0), "error": state.get("error", ""), "blocked": bool(state.get("blocked")),
            "blocked_reason": state.get("blocked_reason", ""), "degraded": bool(state.get("degraded")),
            "llm": state.get("llm", ""), "evidence_flagged": state.get("evidence_flagged", 0)}


def _ingest(trace: dict) -> None:
    with _lock:
        if trace["faithfulness"] is not None and not trace["blocked"]:
            _faith.append(trace["faithfulness"])
        if trace["entity_coverage"] is not None:
            _recall.append(trace["entity_coverage"])
        trace = {**trace, "rolling_faithfulness": _mean(_faith), "rolling_recall_proxy": _mean(_recall),
                 "cache_hit_ratio": round(cachemod.get_semantic_cache().hit_ratio, 4), "sre": sre.snapshot()}
    telemetry.append("traces", trace)
    sre.record(trace)
    sre.evaluate()


def _mean(d) -> float | None:
    return round(sum(d) / len(d), 4) if d else None


def observe(state: dict) -> dict:
    """LangGraph node: returns immediately; the trace is persisted asynchronously."""
    _pool.submit(_safe_ingest, build_trace(state))
    return {}


def _safe_ingest(trace: dict) -> None:
    try:
        _ingest(trace)
    except Exception as e:                      # telemetry must never take the service down
        print(f"[observability] ingest failed: {type(e).__name__}: {e}")


def flush(timeout: float = 10.0) -> None:
    """Wait until all queued traces (and RCA runs they triggered) are processed. For tests and shutdown."""
    _pool.submit(lambda: None).result(timeout)
    rca.join_all(timeout)


def reset() -> None:
    with _lock:
        _faith.clear()
        _recall.clear()


_ROOT = Path(__file__).resolve().parents[2]


def _load(path: str) -> dict | None:
    p = _ROOT / path
    return json.loads(p.read_text()) if p.exists() else None


def kpi_snapshot() -> dict:
    """The 6 mandatory KPIs with targets. Live where measurable online, otherwise from the latest offline run."""
    ev, rt = _load("tests/eval/last_eval.json"), _load("tests/red_team/asr_report.json")
    tok = ledger.summary()
    with _lock:
        faith, recall = _mean(_faith), _mean(_recall)
    snap = sre.snapshot()
    asr = (rt or {}).get("metrics", {})
    return {
        "context_recall": {"live_proxy": recall, "offline_eval": (ev or {}).get("context_recall"), "target": ">= 0.90"},
        "faithfulness": {"rolling": faith, "target": ">= 0.95"},
        "multi_hop_accuracy": {"offline_eval": (ev or {}).get("multi_hop_accuracy"), "target": ">= 0.88"},
        "p95_latency_ms": {"all": snap["p95_ms"], "cache_hits": snap["p95_cache_hit_ms"], "target": "< 2500 (< 400 cached)"},
        "token_reduction_pct": {"pruning": tok["pruning"]["reduction_pct"], "overall": tok["overall"]["reduction_pct"],
                                "target": ">= 40"},
        "adversarial_asr": {"phi_leakage_pct": asr.get("phi_leakage_pct"), "jailbreak_bypass_pct": asr.get("jailbreak_bypass_pct"),
                            "target": "0% PHI, < 2% jailbreak"},
    }

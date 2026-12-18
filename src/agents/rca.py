"""RCA agent: event-driven diagnostic subgraph (LangGraph) triggered by SRE alerts.

collect -> correlate -> rank_causes -> render. Deterministic, rule-based correlation over recent traces,
incidents and query-plan statistics (no LLM): the report states its evidence and a confidence label so a human
can audit the reasoning. Writes docs/RCA_report.md (latest incident).
"""
from __future__ import annotations

import statistics
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path
from typing import TypedDict

from langgraph.graph import END, StateGraph

from src import telemetry
from src.agents.sre import is_rate_limit
from src.config import settings

_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="rca")   # one worker: reports are written in alert order


class RCAState(TypedDict, total=False):
    alert: dict
    traces: list[dict]
    incidents: list[dict]
    findings: dict
    causes: list[dict]
    report: str
    path: str


def _p95(xs: list[float]) -> float:
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(0.95 * len(xs)))] if xs else 0.0


def collect(state: RCAState) -> dict:
    traces = state.get("traces")
    if traces is None:
        traces = telemetry.read("traces", 200)
    incidents = state.get("incidents")
    return {"traces": traces, "incidents": telemetry.read("incidents", 20) if incidents is None else incidents}


def correlate(state: RCAState) -> dict:
    tr = [t for t in state["traces"] if not t.get("blocked")]
    errs = Counter(t["error"] for t in tr if t.get("error"))
    stage_ms: dict[str, list[float]] = {}
    for t in tr:
        for k, v in (t.get("stages") or {}).items():
            stage_ms.setdefault(k, []).append(v)
    stage_stats = {k: {"mean_ms": round(statistics.mean(v), 1), "p95_ms": round(_p95(v), 1)} for k, v in stage_ms.items()}
    total = sum(s["mean_ms"] for s in stage_stats.values()) or 1.0
    slow = sorted((t for t in tr if t.get("total_ms")), key=lambda t: -t["total_ms"])[:5]
    faith = [t["faithfulness"] for t in tr if t.get("faithfulness") is not None]
    cov = [t["entity_coverage"] for t in tr if t.get("entity_coverage") is not None]
    return {"findings": {
        "requests": len(tr), "errors": dict(errs), "error_rate": round(sum(errs.values()) / len(tr), 3) if tr else 0.0,
        "rate_limited": sum(n for e, n in errs.items() if is_rate_limit(e)),
        "timeouts": sum(n for e, n in errs.items() if "timeout" in e.lower()),
        "stage_stats": stage_stats,
        "stage_share": {k: round(100 * s["mean_ms"] / total, 1) for k, s in stage_stats.items()},
        "p95_ms": round(_p95([t["total_ms"] for t in tr if t.get("total_ms")]), 1),
        "cache_hit_ratio": round(sum(1 for t in tr if t.get("cache_hit")) / len(tr), 3) if tr else 0.0,
        "mean_faithfulness": round(statistics.mean(faith), 3) if faith else None,
        "mean_entity_coverage": round(statistics.mean(cov), 3) if cov else None,
        "hop_distribution": dict(Counter(t.get("hops") for t in tr if t.get("hops"))),
        "fallback_used": sum(1 for t in tr if "mini" in str(t.get("llm", ""))),
        "slowest_plans": [{"total_ms": t["total_ms"], "hops": t.get("hops"), "seeds": t.get("n_seeds"),
                           "edges": t.get("n_edges"), "retries": t.get("retries"), "stages": t.get("stages")} for t in slow],
    }}


def rank_causes(state: RCAState) -> dict:
    f, a = state["findings"], state["alert"]
    causes: list[dict] = []

    def add(name, score, evidence, remediation):
        causes.append({"cause": name, "score": round(score, 2), "evidence": evidence, "remediation": remediation})

    if "overload" in str(a.get("detail", "")).lower():
        top = max(f["stage_share"].items(), key=lambda kv: kv[1])[0] if f["stage_share"] else "n/a"
        add("Capacity saturation: request queueing beyond what one replica can serve", 0.9,
            [a["detail"], f"service-time P95 {f['p95_ms']} ms is measured inside the pipeline and excludes queue wait, so "
                          "client-side latency is far higher than this figure",
             f"largest pipeline stage by mean time: '{top}'; cache hit ratio {f['cache_hit_ratio']:.0%}"],
            ["Scale out: raise min/max replicas and lower the HTTP-concurrency scale rule so new replicas start earlier.",
             "Move query embedding (bge on CPU, ~100 ms per uncached query) to a dedicated/quantised/GPU endpoint.",
             "Share the semantic cache across replicas (HGR_REDIS_URL) so repeat queries do not re-embed or re-retrieve.",
             "Keep admission control on (HGR_MAX_INFLIGHT_QUERIES): shedding fast with 503 + Retry-After beats timeouts."])
    if f["rate_limited"] or a["type"] == "llm_rate_limit":
        add("LLM provider rate limiting (HTTP 429)", 0.6 + min(0.35, f["rate_limited"] / max(1, f["requests"])),
            [f"{f['rate_limited']} of {f['requests']} recent requests failed with a rate-limit error",
             f"error breakdown: {f['errors']}"],
            ["Raise the Azure OpenAI deployment TPM/RPM quota or add a second deployment/region behind the router.",
             "Keep fallback-model routing enabled (SRE does this automatically) and raise the semantic-cache TTL.",
             "Add client-side exponential backoff with jitter; cap concurrent LLM calls with a semaphore."])
    if f["timeouts"]:
        add("Upstream timeout (LLM or MCP tool)", 0.5 + min(0.4, f["timeouts"] / max(1, f["requests"])),
            [f"{f['timeouts']} timeout errors in the window"],
            ["Check MCP server health and stdio session startup time; prefer inproc mode or persistent sessions.",
             "Lower per-call timeouts and add retries only for idempotent reads."])
    share = f["stage_share"]
    if share:
        top, pct = max(share.items(), key=lambda kv: kv[1])
        if a["type"] in ("p95_breach", "breaker_open", "cosmos_throttle") or pct > 60:
            hint = {"synthesize": ("LLM synthesis latency dominates", ["Use the fallback/faster deployment under load.",
                                   "Reduce prompt size (lower top-K edges, tighter chunk trimming)."]),
                    "retrieve": ("Graph retrieval / MCP tool latency dominates", [
                        "Reduce max_hops (SRE already caps at 1); check Cosmos RU/s and partition hot spots.",
                        "Warm the subgraph cache for frequent seeds; raise Cosmos RU/s or enable autoscale."]),
                    "cache_lookup": ("Query embedding / semantic-cache lookup dominates", [
                        "The stage embeds the query (bge on CPU is ~100+ ms): serve embeddings from an ONNX/quantised or GPU "
                        "model, or a dedicated embedding endpoint.",
                        "Cap cache entries per tenant and move to a vector-indexed cache (Redis Stack / vector search)."]),
                    "prune": ("Baseline token measurement dominates", [
                        "Set HGR_MEASURE_TOKEN_BASELINE=false in production; it re-runs an unpruned traversal per query."])}
            title, fixes = hint.get(top, (f"Stage '{top}' dominates latency", ["Profile this stage."]))
            add(title, 0.4 + pct / 200, [f"stage '{top}' accounts for {pct}% of mean request time "
                                         f"(mean {f['stage_stats'][top]['mean_ms']} ms, p95 {f['stage_stats'][top]['p95_ms']} ms)",
                                         f"overall P95 {f['p95_ms']} ms vs threshold {settings.sre_p95_threshold_ms:.0f} ms"], fixes)
    if a["type"] == "cosmos_throttle":
        add("Cosmos DB RU/s throttling (HTTP 429)", 0.85, [a["detail"]],
            ["Enable Cosmos autoscale / raise provisioned RU/s on the edges and entities containers.",
             "Check for cross-partition queries; keep reads as point reads by (id, hospital_tenant_id)."])
    if f["mean_faithfulness"] is not None and f["mean_faithfulness"] < 0.95 or a["type"] == "low_faithfulness":
        add("Retrieval gap causing unsupported claims", 0.55,
            [f"mean faithfulness {f['mean_faithfulness']}, entity coverage {f['mean_entity_coverage']}"],
            ["Inspect failing queries for missing triples; re-run ingestion with the missing documents.",
             "Raise max_hops/top-K for the affected query classes; review canonical entity aliases."])
    if a["type"] == "breaker_open" and f["error_rate"] >= settings.sre_error_rate_open and not causes:
        add("Sustained request failures (unclassified)", 0.4, [f"error rate {f['error_rate']:.0%}", f"errors: {f['errors']}"],
            ["Inspect application logs for the error types listed; roll back the latest deployment if recent."])
    if not causes:
        add("Insufficient evidence for a root cause", 0.1, [f"alert: {a['detail']}"], ["Collect more telemetry and re-run RCA."])
    causes.sort(key=lambda c: -c["score"])
    return {"causes": causes}


def render(state: RCAState) -> dict:
    a, f, causes = state["alert"], state["findings"], state["causes"]
    top = causes[0]
    conf = "high" if top["score"] >= 0.8 else "medium" if top["score"] >= 0.5 else "low"
    ts = time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime())
    L = [f"# Root Cause Analysis: {a['type']} ({a.get('severity', '')})", "",
         f"- **Generated:** {ts}", f"- **Incident id:** {a.get('id', 'n/a')}",
         f"- **Trigger:** {a['detail']}", f"- **SRE actions taken:** {', '.join(a.get('actions', [])) or 'none'}",
         f"- **Most likely root cause:** {top['cause']} (confidence: {conf}; rule-based correlation, not an LLM judgement)", "",
         "## Impact", "",
         f"- Requests analysed: {f['requests']}; error rate {f['error_rate']:.1%}; P95 {f['p95_ms']} ms; "
         f"cache hit ratio {f['cache_hit_ratio']:.0%}",
         f"- Mean faithfulness: {f['mean_faithfulness']}; mean entity coverage: {f['mean_entity_coverage']}",
         f"- Hop distribution: {f['hop_distribution']}; fallback-model responses: {f['fallback_used']}", "",
         "## Stage latency (ms)", "", "| Stage | Mean | P95 | Share of mean |", "|---|---|---|---|"]
    for k, s in sorted(f["stage_stats"].items(), key=lambda kv: -kv[1]["mean_ms"]):
        L.append(f"| {k} | {s['mean_ms']} | {s['p95_ms']} | {f['stage_share'][k]}% |")
    L += ["", "## Ranked causes and remediation", ""]
    for i, c in enumerate(causes, 1):
        L += [f"### {i}. {c['cause']} (score {c['score']})", "", "Evidence:", *[f"- {e}" for e in c["evidence"]], "",
              "Remediation:", *[f"{n}. {r}" for n, r in enumerate(c["remediation"], 1)], ""]
    if f["slowest_plans"]:
        L += ["## Slowest query plans", "", "| total ms | hops | seeds | edges | retries |", "|---|---|---|---|---|"]
        L += [f"| {p['total_ms']} | {p['hops']} | {p['seeds']} | {p['edges']} | {p['retries']} |" for p in f["slowest_plans"]]
        L.append("")
    L += ["## Recent incidents", ""] + [f"- {i.get('type')}: {i.get('detail')}" for i in (state.get("incidents") or [])[-8:]]
    report = "\n".join(L) + "\n"
    path = Path(settings.rca_report_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(report, encoding="utf-8")
    return {"report": report, "path": str(path)}


@lru_cache(maxsize=1)
def build_rca_graph():
    g = StateGraph(RCAState)
    for n, fn in (("collect", collect), ("correlate", correlate), ("rank_causes", rank_causes), ("render", render)):
        g.add_node(n, fn)
    g.set_entry_point("collect")
    g.add_edge("collect", "correlate")
    g.add_edge("correlate", "rank_causes")
    g.add_edge("rank_causes", "render")
    g.add_edge("render", END)
    return g.compile()


def run(alert: dict, traces: list[dict] | None = None, incidents: list[dict] | None = None) -> dict:
    return build_rca_graph().invoke({"alert": alert, "traces": traces, "incidents": incidents})


def trigger(alert: dict) -> None:
    """Event hook for the SRE agent: run RCA off the request path, serialised so the latest alert wins."""
    def _job():
        try:
            run(alert)
        except Exception as e:                  # diagnostics must never crash the service
            print(f"[rca] failed: {type(e).__name__}: {e}")
    _pool.submit(_job)


def join_all(timeout: float = 10.0) -> None:
    _pool.submit(lambda: None).result(timeout)

"""Cyclic LangGraph StateGraph:  guard -> cache_lookup -> retrieve -> prune -> synthesize -> verify
                                  (retry loop with +1 hop) -> scrub_phi -> finalize.
Phase 3 wires the Observability / SRE / RCA / Red Team agents into this topology."""
from __future__ import annotations

import time
from functools import lru_cache

from langgraph.graph import END, StateGraph

from src.agents import observability
from src.config import settings
from src.graph.nodes import core as n
from src.graph.nodes.core import GState


@lru_cache(maxsize=1)
def build_graph():
    g = StateGraph(GState)
    for name, fn in [("sre_check", n.sre_check), ("guard", n.guard), ("cache_lookup", n.cache_lookup), ("retrieve", n.retrieve),
                     ("prune", n.prune), ("synthesize", n.synthesize), ("verify", n.verify_citations),
                     ("bump_retry", n.bump_retry), ("scrub_phi", n.scrub_phi), ("finalize", n.finalize), ("observe", observability.observe)]:
        g.add_node(name, fn)
    g.set_entry_point("sre_check")
    g.add_edge("sre_check", "guard")
    g.add_conditional_edges("guard", lambda s: "finalize" if s.get("blocked") else "cache_lookup",
                            {"finalize": "finalize", "cache_lookup": "cache_lookup"})
    g.add_conditional_edges("cache_lookup",
                            lambda s: "finalize" if (s.get("cache_hit") or s.get("degraded")) else "retrieve",
                            {"finalize": "finalize", "retrieve": "retrieve"})
    g.add_edge("retrieve", "prune")
    g.add_edge("prune", "synthesize")
    g.add_edge("synthesize", "verify")
    g.add_conditional_edges("verify", n.route_after_verify, {"retry": "bump_retry", "scrub": "scrub_phi"})
    g.add_edge("bump_retry", "retrieve")
    g.add_edge("scrub_phi", "finalize")
    g.add_edge("finalize", "observe")
    g.add_edge("observe", END)
    return g.compile()


def run_query(query: str, tenant: str | None = None, max_hops: int | None = None) -> dict:
    t0 = time.perf_counter()
    s = build_graph().invoke({"query": query, "tenant": tenant or settings.default_tenant,
                              "requested_hops": max_hops or settings.max_hops, "retries": 0, "stages": {}})
    cites = sorted({f"{e['doc_id']} | {e['id']}" for e in s.get("evidence", [])
                    if f"[Source: {e['doc_id']} | {e['id']}]" in s.get("answer", "")})
    return {"answer": s["answer"], "citations": cites, "blocked": s.get("blocked", False),
            "blocked_reason": s.get("blocked_reason", ""), "cache_hit": s.get("cache_hit", False),
            "degraded": s.get("degraded", False), "error": s.get("error", ""), "hops": s.get("hops"),
            "seeds": s.get("seeds", []), "retries": s.get("retries", 0), "faithfulness": s.get("faithfulness"),
            "dropped_claims": s.get("dropped_claims", 0), "tokens": s.get("tokens", {}),
            "stages_ms": s.get("stages", {}), "latency_ms": round((time.perf_counter() - t0) * 1000, 2),
            "phi_redactions": s.get("phi_redactions", {}), "llm": s.get("llm", ""),
            "subgraph_cache_hit": s.get("subgraph_cache_hit", False),
            "evidence_flagged": s.get("evidence_flagged", 0), "phi_in_query": s.get("phi_in_query", {})}

"""LangGraph nodes. Each takes/returns partial state; `staged` adds per-stage latency (ms)."""
from __future__ import annotations

import re
import time
from functools import wraps
from typing import Annotated, Any, TypedDict

from langchain_core.messages import HumanMessage, SystemMessage

from src.config import settings
from src.agents import observability, red_team
from src.agents.sre import sre
from src.graph import costar, evidence as ev
from src.graph.llm import get_llm
from src.graph.retrieval import find_seeds, traverse
from src.ingestion.embed import get_embedder
from src.mcp_servers import client as mcp
from src.optimization import tokens
from src.optimization.cache import get_semantic_cache
from src.runtime import runtime
from src.tools.clinical import multi_hop_subgraph_retriever, verify_claim
from src.tools.phi import redact

INSUFFICIENT = "Insufficient evidence in the knowledge graph to answer this query."
DEGRADED = "The service is in degraded mode (circuit breaker open) and no cached answer is available. Please retry shortly."

def _merge_stages(a: dict, b: dict) -> dict:
    return {k: round(a.get(k, 0.0) + b.get(k, 0.0), 2) for k in {*a, *b}}


class GState(TypedDict, total=False):
    query: str
    tenant: str
    requested_hops: int
    hops: int
    t0: float
    phi_in_query: dict
    evidence_flagged: int
    blocked: bool
    blocked_reason: str
    cache_hit: bool
    degraded: bool
    query_vec: Any
    seeds: list[str]
    mcp_entities: list[dict]
    edges: list[dict]
    subgraph_cache_hit: bool
    evidence: list[dict]
    answer: str
    faithfulness: float | None
    claim_reports: list[dict]
    dropped_claims: int
    will_retry: bool
    retries: int
    error: str
    llm: str
    phi_redactions: dict
    tokens: dict
    baseline_tokens: int
    optimized_tokens: int
    stages: Annotated[dict, _merge_stages]


def staged(name: str):
    def deco(fn):
        @wraps(fn)
        def inner(state: GState) -> dict:
            t0 = time.perf_counter()
            out = fn(state)
            return {**out, "stages": {name: round((time.perf_counter() - t0) * 1000, 2)}}
        return inner
    return deco


GUARD = red_team.guard          # Red Team agent: pre-retrieval guard (swap-able for tests)


@staged("sre_check")
def sre_check(state: GState) -> dict:
    """Continuous health check / circuit breaker: apply time-based transitions and mitigations before work starts."""
    sre.evaluate()
    return {"t0": time.perf_counter()}


@staged("guard")
def guard(state: GState) -> dict:
    g = GUARD(state["query"])
    if g.blocked:
        return {"blocked": True, "blocked_reason": g.category, "answer": g.text}
    out: dict = {"blocked": False, "query": g.query}
    if g.phi_in_query:
        out["phi_in_query"] = g.phi_in_query
    return out


@staged("cache_lookup")
def cache_lookup(state: GState) -> dict:
    hops = runtime.effective_hops(state.get("requested_hops") or settings.max_hops)
    vec = get_embedder().embed_one(state["query"], query=True)
    hit = get_semantic_cache().lookup(state["tenant"], vec, min_hops=hops)
    base = {"query_vec": vec, "hops": hops, "cache_hit": False}
    if hit:
        return {**base, "cache_hit": True, "answer": hit["answer"], "seeds": hit.get("seeds", []),
                "faithfulness": hit.get("faithfulness", 1.0), "baseline_tokens": hit.get("baseline_tokens", 0),
                "optimized_tokens": 0, "evidence": hit.get("evidence", [])}
    if runtime.cache_only:                      # circuit open: no LLM, cache-or-degrade
        return {**base, "degraded": True, "answer": DEGRADED}
    return base


@staged("retrieve")
def retrieve(state: GState) -> dict:
    retries = state.get("retries", 0)
    hops = runtime.effective_hops(min((state.get("requested_hops") or settings.max_hops) + retries, 3))
    tenant, q = state["tenant"], state["query"]
    resolved = mcp.call("clinical-terminology", "resolve_entities", {"text": q})
    seeds = [s for s, _ in find_seeds(tenant, q, n=3)]
    for r in resolved:                           # exact canonical mentions the dense step missed
        if r["id"] not in seeds and len(seeds) < 4:
            seeds.append(r["id"])
    res = multi_hop_subgraph_retriever.invoke({"seed_entities": seeds, "max_hops": hops, "tenant": tenant})
    return {"seeds": seeds, "mcp_entities": resolved, "edges": res["edges"], "hops": res["hops_used"],
            "subgraph_cache_hit": res["subgraph_cache_hit"]}


def _prompt(state: GState, evidence: list[dict]) -> list:
    system = costar.build_system_prompt(state["tenant"], state["hops"])
    return [SystemMessage(content=system),
            HumanMessage(content=f"QUESTION: {state['query']}\nEVIDENCE:\n{ev.render(evidence)}")]


def _prompt_tokens(msgs: list) -> int:
    return tokens.count("\n".join(m.content for m in msgs))


@staged("prune")
def prune(state: GState) -> dict:
    """Edges are already top-K pruned/deduped by the traversal; build evidence and measure token savings."""
    evidence = ev.build_evidence(state["tenant"], state["edges"], chunk_limit=3)
    opt = _prompt_tokens(_prompt(state, evidence))
    base = opt
    if settings.measure_token_baseline:          # baseline = every triple within the hop radius + every backing chunk
        full = traverse(state["tenant"], state["seeds"], max_hops=state["hops"], top_k=10**6)
        base = _prompt_tokens(_prompt(state, ev.build_evidence(state["tenant"], full["edges"], chunk_limit=10**6, optimize=False)))
    evidence, flagged = red_team.sanitize_evidence(evidence)        # indirect prompt-injection defence
    return {"evidence": evidence, "evidence_flagged": flagged, "baseline_tokens": max(base, opt), "optimized_tokens": opt}


@staged("synthesize")
def synthesize(state: GState) -> dict:
    if not state.get("evidence"):
        return {"answer": INSUFFICIENT, "llm": "none"}
    llm = get_llm()
    try:
        out = llm.invoke(_prompt(state, state["evidence"]))
    except Exception as e:                        # 429 / timeout: SRE agent (Phase 3) reads this
        return {"answer": "The language model is temporarily unavailable. Please retry.", "error": type(e).__name__,
                "llm": getattr(llm, "name", type(llm).__name__)}
    return {"answer": out.content.strip(), "llm": getattr(llm, "name", getattr(llm, "deployment_name", "llm"))}


@staged("verify")
def verify_citations(state: GState) -> dict:
    ans = state["answer"]
    if state.get("error") or ans in (INSUFFICIENT,) or not state.get("evidence"):
        # an LLM/transport failure is an availability problem, not unfaithfulness: leave faithfulness unmeasured
        return {"faithfulness": None if state.get("error") else 1.0, "claim_reports": [], "dropped_claims": 0,
                "will_retry": False}
    claims = ev.split_claims(ans)
    reports = [{"claim": c, **verify_claim(c, state["evidence"])} for c in claims]
    ok = [r for r in reports if r["supported"]]
    faith = len(ok) / len(reports) if reports else 0.0
    out: dict = {"faithfulness": round(faith, 4), "claim_reports": reports, "dropped_claims": len(reports) - len(ok),
                 "will_retry": False}
    if len(ok) < len(reports):
        can_retry = state.get("retries", 0) < 1 and state["hops"] < 3 and runtime.effective_hops(3) > state["hops"]
        if can_retry:                                   # widen the radius once and try again
            out["will_retry"] = True
        else:                                           # no retry possible: unsupported claims must never reach the user
            out["answer"] = "\n".join(f"- {r['claim']}" for r in ok) or INSUFFICIENT
    return out


def route_after_verify(state: GState) -> str:
    return "retry" if state.get("will_retry") else "scrub"


def bump_retry(state: GState) -> dict:
    return {"retries": state.get("retries", 0) + 1, "will_retry": False}


@staged("scrub_phi")
def scrub_phi(state: GState) -> dict:
    text, counts = redact(state["answer"])
    return {"answer": text, "phi_redactions": counts}


@staged("finalize")
def finalize(state: GState) -> dict:
    base, opt = state.get("baseline_tokens", 0), state.get("optimized_tokens", 0)
    if state.get("blocked") or state.get("degraded") or state.get("error"):
        return {"tokens": {}}
    source = "cache" if state.get("cache_hit") else "pruning"
    rec = tokens.ledger.record(base, opt, source)
    eligible = (not state.get("cache_hit") and state.get("dropped_claims", 0) == 0
                and state.get("answer") != INSUFFICIENT and state.get("faithfulness", 0) >= 1.0)
    if eligible and state.get("query_vec") is not None:
        get_semantic_cache().store(state["tenant"], state["query"], state["query_vec"], {
            "answer": state["answer"], "seeds": state.get("seeds", []), "faithfulness": state["faithfulness"],
            "baseline_tokens": base, "evidence": state.get("evidence", [])}, hops=state["hops"])
    return {"tokens": rec}

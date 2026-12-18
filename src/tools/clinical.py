"""Typed LangChain tools bound to the LangGraph reasoning node (spec section 5)."""
from __future__ import annotations

import re
from typing import Annotated

from langchain_core.tools import InjectedToolArg, tool

from src.config import settings
from src.graph.evidence import CITATION_RE
from src.mcp_servers import client as mcp
from src.optimization.cache import get_subgraph_cache
from src.runtime import runtime
from src.tools.phi import redact

_STOP = {"that", "with", "this", "from", "have", "been", "which", "their", "also", "does", "than", "when",
         "into", "such", "must", "will", "only", "other", "under", "per", "for", "and", "the", "are", "was"}
SUPPORT_THRESHOLD = 0.5


def _content_words(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9]{4,}", text.lower()) if w not in _STOP}


def verify_claim(claim: str, evidence: list[dict]) -> dict:
    """A claim is supported iff it cites >=1 source, every cited (doc, id) exists in the evidence, and its
    content words are covered (>= 50%) by the cited evidence text."""
    cites = CITATION_RE.findall(claim)
    if not cites:
        return {"supported": False, "reason": "no_citation", "cited": []}
    by_id = {(e["doc_id"], e["id"]): e for e in evidence}
    cited_text, unknown = [], []
    for doc, nid in cites:
        e = by_id.get((doc, nid))
        (cited_text.append(e["text"]) if e else unknown.append(f"{doc} | {nid}"))
    if unknown:
        return {"supported": False, "reason": "unknown_source", "cited": [f"{d} | {i}" for d, i in cites],
                "unknown": unknown}
    words = _content_words(CITATION_RE.sub("", claim))
    if not words:
        return {"supported": True, "reason": "ok", "cited": [f"{d} | {i}" for d, i in cites], "coverage": 1.0}
    coverage = len(words & _content_words(" ".join(cited_text))) / len(words)
    return {"supported": coverage >= SUPPORT_THRESHOLD, "reason": "ok" if coverage >= SUPPORT_THRESHOLD else "low_overlap",
            "cited": [f"{d} | {i}" for d, i in cites], "coverage": round(coverage, 3)}


@tool
def phi_redaction_scrubber(text: str) -> str:
    """Redact PHI (names, SSN, MRN, DOB, phone, email, dates, IPs) from text before it leaves the system."""
    return redact(text)[0]


@tool
def multi_hop_subgraph_retriever(seed_entities: list[str], max_hops: int = 2,
                                 tenant: Annotated[str, InjectedToolArg] = "") -> dict:
    """Traverse 1-3 hops from canonical seed entities and return the top-K pruned, provenance-linked triples.
    The hop radius is capped by the SRE agent's current hop_cap. Results are cached per (tenant, seeds, hops).
    `tenant` is injected by the runtime from the authenticated request; it is hidden from the LLM tool schema."""
    tenant = tenant or settings.default_tenant
    hops = runtime.effective_hops(max(1, min(int(max_hops), 3)))
    top_k = settings.prune_top_k
    cache = get_subgraph_cache()
    hit = cache.get(tenant, seed_entities, hops, top_k)
    if hit is not None:
        return {**hit, "hops_used": hops, "subgraph_cache_hit": True}
    res = mcp.call("azure-cosmos-graph", "subgraph",
                   {"tenant": tenant, "seeds": list(seed_entities), "max_hops": hops, "top_k": top_k})
    cache.put(tenant, seed_entities, hops, top_k, res)
    return {**res, "hops_used": hops, "subgraph_cache_hit": False}


@tool
def citation_verifier(claim: str, subgraph_context: list[dict]) -> dict:
    """Check that a claim carries [Source: Doc_ID | Node/Edge_ID] citations that exist in the supplied evidence
    (`subgraph_context`: list of {doc_id, id, text}) and that the evidence actually covers the claim's content."""
    return verify_claim(claim, subgraph_context)


TOOLS = [phi_redaction_scrubber, multi_hop_subgraph_retriever, citation_verifier]

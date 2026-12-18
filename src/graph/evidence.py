"""Evidence rendering + citation parsing. Citation form (spec section 2): [Source: Doc_ID | Node/Edge_ID]."""
from __future__ import annotations

import re

from src.graph.retrieval import chunks_for
from src.ingestion.normalize import get_terminology
from src.storage.graph_store import get_store

SYMMETRIC = {"INTERACTS_WITH"}      # A-INTERACTS_WITH-B == B-INTERACTS_WITH-A: one triple is enough

CITATION_RE = re.compile(r"\[Source:\s*([^|\]]+?)\s*\|\s*([^\]]+?)\s*\]")


def edge_id(e: dict) -> str:
    return f"{e['source']}|{e['relation']}|{e['target']}"


def _name(tenant: str, eid: str) -> str:
    ent = get_store().get_entity(tenant, eid)
    return ent["name"] if ent else eid


def _dedupe_symmetric(edges: list[dict]) -> list[dict]:
    seen, out = set(), []
    for e in edges:                                     # edges arrive sorted by score, so the best of a pair wins
        key = (e["relation"], *sorted((e["source"], e["target"]))) if e["relation"] in SYMMETRIC else edge_id(e)
        if key not in seen:
            seen.add(key)
            out.append(e)
    return out


def _trim_chunk(text: str, entity_ids: set[str]) -> str:
    """Keep the section header plus only the sentences / table rows that mention an entity in the subgraph.
    Text is kept verbatim, so citations to the chunk stay honest."""
    term = get_terminology()
    parts = re.split(r"(?<=[.!?])\s+|\n", text)
    head = parts[0] if parts and parts[0].startswith("[") and parts[0].endswith("]") else ""
    keep = [p for p in parts if p and p != head and entity_ids & set(term.find_in_text(p))]
    return " ".join(([head] if head else []) + keep) if keep else " ".join(text.split())


def build_evidence(tenant: str, edges: list[dict], chunk_limit: int = 3, optimize: bool = True) -> list[dict]:
    """Edge-level evidence (one line per triple) + the source chunks backing the top edges.
    optimize=True: symmetric-duplicate removal + chunk sentence trimming. optimize=False is the naive baseline."""
    if optimize:
        edges = _dedupe_symmetric(edges)
    ev = []
    for e in edges:
        text = f"{_name(tenant, e['source'])} {e['relation'].lower().replace('_', ' ')} {_name(tenant, e['target'])}"
        ev.append({"kind": "edge", "doc_id": e.get("doc_id") or "graph", "id": edge_id(e), "text": text})
    ent_ids = {x for e in edges for x in (e["source"], e["target"])}
    for c in chunks_for(tenant, edges, limit=chunk_limit):
        body = _trim_chunk(c["text"], ent_ids) if optimize else " ".join(c["text"].split())
        ev.append({"kind": "chunk", "doc_id": c["doc_id"], "id": c["id"], "text": body})
    return ev


def render(evidence: list[dict]) -> str:
    return "\n".join(f"- [Source: {e['doc_id']} | {e['id']}] {e['text']}" for e in evidence)


def split_claims(answer: str) -> list[str]:
    return [l.strip().lstrip("-*• ").strip() for l in answer.splitlines() if l.strip().lstrip("-*• ").strip()]

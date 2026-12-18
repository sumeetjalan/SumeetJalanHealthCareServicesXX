"""Hybrid retrieval core: dense entry-point lookup -> RRF with graph centrality -> BFS (1-3 hops) -> top-K pruning."""
from __future__ import annotations

from collections import defaultdict

from src.config import settings
from src.ingestion.embed import get_embedder
from src.ingestion.normalize import get_terminology
from src.storage.graph_store import get_store


def rrf(rankings: list[list[str]], k: int | None = None) -> dict[str, float]:
    """Reciprocal Rank Fusion: score(d) = sum 1/(k + rank)."""
    k = k or settings.rrf_k
    scores: dict[str, float] = defaultdict(float)
    for ranking in rankings:
        for rank, d in enumerate(ranking, start=1):
            scores[d] += 1.0 / (k + rank)
    return dict(scores)


def find_seeds(tenant: str, query: str, n: int = 3, rrf_k: int | None = None) -> list[tuple[str, float]]:
    """Entry points: (a) exact canonical mentions, (b) dense entity hits, (c) entities of dense chunk/community hits,
    fused by RRF against a graph-centrality ranking."""
    store, emb = get_store(), get_embedder()
    qv = emb.embed_one(query, query=True)
    lexical = get_terminology().find_in_text(query)
    ent_hits = [h["id"] for h, _ in store.vector_search(tenant, "entity", qv, 8)]
    chunk_hits: list[str] = []
    for h, _ in store.vector_search(tenant, "chunk", qv, 4):
        for e in h.get("entity_ids", []):
            if e not in chunk_hits:
                chunk_hits.append(e)
    comm_hits: list[str] = []
    for h, _ in store.vector_search(tenant, "community", qv, 2):
        comm_hits += [m for m in h.get("members", []) if m not in comm_hits]
    candidates = set(lexical) | set(ent_hits) | set(chunk_hits[:8])
    degree = {e: len(store.neighbors(tenant, e)) for e in candidates}
    centrality = sorted(candidates, key=lambda e: -degree[e])
    dense = list(dict.fromkeys(ent_hits + chunk_hits + comm_hits))
    # exact mentions get a strong lexical ranking list (highest precision signal)
    fused = rrf([lexical, lexical, dense, centrality], rrf_k)
    ranked = sorted(((e, s) for e, s in fused.items() if e in candidates), key=lambda x: -x[1])
    return ranked[:n]


def traverse(tenant: str, seeds: list[str], max_hops: int | None = None, top_k: int | None = None,
             decay: float = 0.7) -> dict:
    """BFS over typed edges up to max_hops; per-seed top-K pruning by hop-decayed weight; dedup triples."""
    max_hops = max_hops or settings.max_hops
    top_k = top_k or settings.prune_top_k
    store = get_store()
    raw_total, kept = 0, {}
    for seed in seeds:
        frontier, visited, scored = {seed}, {seed}, {}
        for hop in range(1, max_hops + 1):
            nxt = set()
            for node in frontier:
                for e in store.neighbors(tenant, node):
                    raw_total += 1
                    key = (e["source"], e["relation"], e["target"])
                    s = e["weight"] * decay ** (hop - 1)
                    if key not in scored or s > scored[key][0]:
                        scored[key] = (s, hop, e)
                    other = e["target"] if e["direction"] == "out" else e["source"]
                    if other not in visited:
                        visited.add(other)
                        nxt.add(other)
            frontier = nxt
        for key, (s, hop, e) in sorted(scored.items(), key=lambda kv: -kv[1][0])[:top_k]:
            if key not in kept or s > kept[key]["score"]:
                kept[key] = {"source": e["source"], "relation": e["relation"], "target": e["target"],
                             "weight": e["weight"], "score": round(s, 3), "hop": hop,
                             "provenance": e["provenance"], "doc_id": e.get("doc_id", "")}
    return {"seeds": seeds, "edges": sorted(kept.values(), key=lambda x: -x["score"]),
            "raw_edge_visits": raw_total}


def chunks_for(tenant: str, edges: list[dict], limit: int = 6) -> list[dict]:
    store, seen, out = get_store(), set(), []
    for e in edges:
        for cid in e["provenance"]:
            if cid not in seen and len(out) < limit:
                seen.add(cid)
                c = store.get_chunk(tenant, cid)
                if c:
                    out.append({k: c[k] for k in ("id", "doc_id", "section", "text")})
    return out

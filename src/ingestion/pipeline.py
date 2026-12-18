"""Idempotent ingestion CLI: docs -> chunks -> triples -> canonical graph -> embeddings -> store.

    python -m src.ingestion.pipeline [--tenant hospital_demo] [--data-dir data/seed]
"""
from __future__ import annotations

import argparse
import time
from collections import defaultdict
from pathlib import Path

import networkx as nx

from src.config import settings
from src.ingestion.chunk import chunk_document
from src.ingestion.embed import get_embedder
from src.ingestion.extract import extract
from src.ingestion.loaders import load_corpus
from src.ingestion.normalize import get_terminology
from src.storage import blob
from src.storage.graph_store import MemoryGraphStore, get_store


def build(tenant: str, data_dir: str, store=None, verbose: bool = True) -> dict:
    t0 = time.time()
    store = store or get_store()
    term, emb = get_terminology(), get_embedder()

    # Step 1-2: load + chunk (+ bi-directional chunk<->entity pointers)
    chunks, ent_chunks = [], defaultdict(list)
    for doc_id, text in load_corpus(data_dir).items():
        for c in chunk_document(doc_id, text):
            c.entity_ids = term.find_in_text(c.text)
            for e in c.entity_ids:
                ent_chunks[e].append(c.chunk_id)
            chunks.append(c)

    # Step 1 (triples) + Step 3 (already canonical IDs); merge duplicates, corroboration raises weight
    merged: dict[tuple, dict] = {}
    for c in chunks:
        for t in extract(c):
            k = (t.head, t.relation, t.tail)
            e = merged.setdefault(k, {"source": t.head, "relation": t.relation, "target": t.tail,
                                      "weight": t.weight, "provenance": [], "doc_id": c.doc_id})
            if c.chunk_id not in e["provenance"]:
                e["provenance"].append(c.chunk_id)
                e["weight"] = round(t.weight + 0.1 * (len(e["provenance"]) - 1), 3)
    edges = list(merged.values())

    entities = []
    for eid, meta in term.entries.items():
        entities.append({"id": eid, "name": meta["name"], "type": meta["type"], "aliases": meta.get("aliases", []),
                         "chunk_ids": ent_chunks.get(eid, []),
                         "description": f"{meta['name']} ({meta['type']}); also known as {', '.join(meta.get('aliases', [])) or 'n/a'}"})

    # Communities (hierarchical level above entities) via modularity clustering
    g = nx.Graph()
    g.add_nodes_from(e["id"] for e in entities)
    g.add_edges_from((e["source"], e["target"]) for e in edges)
    names = {e["id"]: e["name"] for e in entities}
    communities = []
    for i, members in enumerate(nx.community.greedy_modularity_communities(g)):
        if len(members) < 2:
            continue
        rels = [f"{names[e['source']]} {e['relation'].lower().replace('_', ' ')} {names[e['target']]}"
                for e in edges if e["source"] in members and e["target"] in members]
        summary = f"Community of {', '.join(sorted(names[m] for m in members))}. " + "; ".join(rels[:12])
        communities.append({"id": f"COMM:{i:02d}", "members": sorted(members), "summary": summary})

    # Step 4: three-level embeddings
    ev =emb.embed([e["description"] for e in entities])
    for e, v in zip(entities, ev):
        e["embedding"] = v
    chunk_docs = [{"id": c.chunk_id, "doc_id": c.doc_id, "section": c.section, "text": c.text,
                   "token_count": c.token_count, "entity_ids": c.entity_ids} for c in chunks]
    for c, v in zip(chunk_docs, emb.embed([c["text"] for c in chunk_docs])):
        c["embedding"] = v
    for c, v in zip(communities, emb.embed([c["summary"] for c in communities])):
        c["embedding"] = v

    # Step 5/6: index + persist
    store.upsert(tenant, entities, edges, chunk_docs, communities)
    if isinstance(store, MemoryGraphStore):
        snap = store.save(tenant)
        if blob.enabled():
            blob.upload_file(snap, f"snapshots/{snap.name}")
    report = {**store.stats(tenant), "embedder": emb.backend, "seconds": round(time.time() - t0, 2)}
    if verbose:
        print("[ingest]", report)
    return report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tenant", default=settings.default_tenant)
    ap.add_argument("--data-dir", default=settings.data_dir)
    ap.add_argument("--upload", action="store_true", help="upload raw docs to Azure Blob first")
    a = ap.parse_args()
    if a.upload and blob.enabled():
        for p in Path(a.data_dir).iterdir():
            blob.upload_file(p)
    build(a.tenant, a.data_dir)


if __name__ == "__main__":
    main()

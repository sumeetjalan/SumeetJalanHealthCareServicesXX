"""Step 5/6: hybrid property-graph + vector store, partitioned by hospital_tenant_id.

`MemoryGraphStore` is the local-first backend (JSON snapshot persistence, numpy cosine
search). `CosmosGraphStore` (cosmos.py) implements the same interface on Azure Cosmos DB.
Every read/write takes a tenant id; there is no cross-tenant API.
"""
from __future__ import annotations

import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Protocol

import numpy as np

from src.config import settings

LEVELS = ("entity", "community", "chunk")
_TENANT_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


def _check_tenant(tenant: str) -> str:
    if not _TENANT_RE.match(tenant):
        raise ValueError(f"invalid tenant id: {tenant!r}")
    return tenant


class GraphStore(Protocol):
    def upsert(self, tenant: str, entities: list[dict], edges: list[dict],
               chunks: list[dict], communities: list[dict]) -> None: ...
    def vector_search(self, tenant: str, level: str, vec: np.ndarray, k: int) -> list[tuple[dict, float]]: ...
    def neighbors(self, tenant: str, entity_id: str) -> list[dict]: ...
    def get_entity(self, tenant: str, entity_id: str) -> dict | None: ...
    def get_chunk(self, tenant: str, chunk_id: str) -> dict | None: ...
    def all_edges(self, tenant: str) -> list[dict]: ...
    def all_entities(self, tenant: str) -> list[dict]: ...
    def stats(self, tenant: str) -> dict: ...


class MemoryGraphStore:
    def __init__(self):
        self._t: dict[str, dict] = defaultdict(lambda: {
            "entity": {}, "chunk": {}, "community": {}, "edges": [], "adj": defaultdict(list)})

    def upsert(self, tenant, entities, edges, chunks, communities):
        """Full-snapshot semantics for edges: the edge list/adjacency is REPLACED by `edges`
        (the ingestion pipeline always rebuilds a tenant from its whole corpus). Nodes are merged by id."""
        t = self._t[_check_tenant(tenant)]
        for e in entities:
            t["entity"][e["id"]] = e
        for c in chunks:
            t["chunk"][c["id"]] = c
        for c in communities:
            t["community"][c["id"]] = c
        t["edges"] = list(edges)
        t["adj"] = defaultdict(list)
        for ed in edges:  # adjacency list: entity -> typed edge -> target (and reverse for traversal)
            t["adj"][ed["source"]].append({**ed, "direction": "out"})
            t["adj"][ed["target"]].append({**ed, "direction": "in"})

    def vector_search(self, tenant, level, vec, k):
        items = [i for i in self._t[tenant][level].values() if "embedding" in i]
        if not items:
            return []
        mat = np.asarray([i["embedding"] for i in items], dtype=np.float32)
        sims = mat @ vec  # unit-normalised vectors -> cosine
        order = np.argsort(-sims)[:k]
        return [(items[i], float(sims[i])) for i in order]

    def neighbors(self, tenant, entity_id):
        return self._t[tenant]["adj"].get(entity_id, [])

    def get_entity(self, tenant, entity_id):
        return self._t[tenant]["entity"].get(entity_id)

    def get_chunk(self, tenant, chunk_id):
        return self._t[tenant]["chunk"].get(chunk_id)

    def all_edges(self, tenant):
        return self._t[tenant]["edges"]

    def all_entities(self, tenant):
        return list(self._t[tenant]["entity"].values())

    def stats(self, tenant):
        t = self._t[tenant]
        return {"entities": len(t["entity"]), "edges": len(t["edges"]),
                "chunks": len(t["chunk"]), "communities": len(t["community"])}

    # --- graph snapshots (persisted to Blob in azure mode) ---
    def snapshot(self, tenant: str) -> dict:
        t = self._t[tenant]
        return {"tenant": tenant, "entities": list(t["entity"].values()), "edges": t["edges"],
                "chunks": list(t["chunk"].values()), "communities": list(t["community"].values())}

    def save(self, tenant: str, directory: str | None = None) -> Path:
        d = Path(directory or settings.snapshot_dir)
        d.mkdir(parents=True, exist_ok=True)
        p = d / f"{_check_tenant(tenant)}.json"
        p.write_text(json.dumps(self.snapshot(tenant), default=lambda o: o.tolist()))
        return p

    def load(self, tenant: str, directory: str | None = None) -> bool:
        p = Path(directory or settings.snapshot_dir) / f"{_check_tenant(tenant)}.json"
        if not p.exists():
            return False
        s = json.loads(p.read_text())
        for grp in ("entities", "chunks", "communities"):
            for it in s[grp]:
                if "embedding" in it:
                    it["embedding"] = np.asarray(it["embedding"], dtype=np.float32)
        self.upsert(tenant, s["entities"], s["edges"], s["chunks"], s["communities"])
        return True


_store: GraphStore | None = None


def get_store() -> GraphStore:
    global _store
    if _store is None:
        if settings.store_backend == "azure":
            from src.storage.cosmos import CosmosGraphStore
            _store = CosmosGraphStore()
        else:
            _store = MemoryGraphStore()
    return _store

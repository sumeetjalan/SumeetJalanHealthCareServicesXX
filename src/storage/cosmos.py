"""Azure Cosmos DB (NoSQL API) graph + vector store, partition key /hospital_tenant_id.

Containers: entities, edges (adjacency docs), chunks, communities. Vector index (DiskANN)
on /embedding. KNOWN LIMIT: one adjacency doc per entity (2 MB Cosmos item cap; fine at demo scale, shard for hubs). NOTE: written against the azure-cosmos SDK but NOT exercised without a live
account in this environment; validate during Phase 4 provisioning.
"""
from __future__ import annotations

import functools

import numpy as np
from azure.cosmos import CosmosClient, PartitionKey
from azure.cosmos.exceptions import CosmosHttpResponseError, CosmosResourceNotFoundError

from src.config import settings

DIM = 768
_VECTOR_POLICY = lambda: {"vectorEmbeddings": [{"path": "/embedding", "dataType": "float32",
                                                "distanceFunction": "cosine", "dimensions": DIM}]}
_INDEX_POLICY = lambda: {"indexingMode": "consistent", "includedPaths": [{"path": "/*"}],
                         "excludedPaths": [{"path": "/embedding/*"}, {"path": '/"_etag"/?'}],
                         "vectorIndexes": [{"path": "/embedding", "type": "diskANN"}]}
_LEVEL_CONTAINER = {"entity": "entities", "community": "communities", "chunk": "chunks"}


def _throttle_aware(fn):
    """Report Cosmos RU/s throttling (HTTP 429) to the SRE agent on every data-path call, then re-raise."""
    @functools.wraps(fn)
    def inner(*a, **k):
        try:
            return fn(*a, **k)
        except CosmosHttpResponseError as e:
            if getattr(e, "status_code", None) == 429:
                from src.agents.sre import sre
                sre.record_signal("cosmos_throttle")
            raise
    return inner


class CosmosGraphStore:
    def __init__(self):
        self.client = CosmosClient(settings.cosmos_endpoint, credential=settings.cosmos_key)
        self.db = self.client.create_database_if_not_exists(settings.cosmos_database)
        pk = PartitionKey(path="/hospital_tenant_id")
        self.c = {}
        for name in ("entities", "chunks", "communities"):
            self.c[name] = self.db.create_container_if_not_exists(
                id=name, partition_key=pk, vector_embedding_policy=_VECTOR_POLICY(),
                indexing_policy=_INDEX_POLICY())
        self.c["edges"] = self.db.create_container_if_not_exists(id="edges", partition_key=pk)

    @staticmethod
    def _doc(tenant: str, d: dict) -> dict:
        d = {**d, "hospital_tenant_id": tenant}
        if "embedding" in d:
            d["embedding"] = [float(x) for x in d["embedding"]]
        return d

    @_throttle_aware
    def upsert(self, tenant, entities, edges, chunks, communities):
        for name, items in (("entities", entities), ("chunks", chunks), ("communities", communities)):
            for it in items:
                self.c[name].upsert_item(self._doc(tenant, it))
        # adjacency list per source entity: one doc, point-readable by (id, tenant)
        adj: dict[str, list] = {}
        for ed in edges:
            adj.setdefault(ed["source"], []).append({**ed, "direction": "out"})
            adj.setdefault(ed["target"], []).append({**ed, "direction": "in"})
        for eid, lst in adj.items():
            self.c["edges"].upsert_item({"id": eid, "hospital_tenant_id": tenant, "edges": lst})
        # full-snapshot semantics for edges (same as MemoryGraphStore); nodes are merged by id there, but a rebuild
        # must also retire documents that disappeared from the corpus, so prune stale ids in every container
        keep = {"edges": set(adj), "entities": {e["id"] for e in entities}, "chunks": {c["id"] for c in chunks},
                "communities": {c["id"] for c in communities}}
        for name, ids in keep.items():
            for old in list(self.c[name].query_items("SELECT c.id FROM c", partition_key=tenant)):
                if old["id"] not in ids:
                    self.c[name].delete_item(old["id"], partition_key=tenant)

    @_throttle_aware
    def vector_search(self, tenant, level, vec, k):
        # c.* so hits carry the same fields as MemoryGraphStore (embedding stays in the item; it is small vs. RU cost of a join)
        q = ("SELECT TOP @k c.*, VectorDistance(c.embedding, @v) AS score FROM c "
             "ORDER BY VectorDistance(c.embedding, @v)")
        rows = self.c[_LEVEL_CONTAINER[level]].query_items(
            q, parameters=[{"name": "@k", "value": k}, {"name": "@v", "value": [float(x) for x in vec]}],
            partition_key=tenant)
        return [(r, float(r["score"])) for r in rows]

    @_throttle_aware
    def neighbors(self, tenant, entity_id):
        try:
            return self.c["edges"].read_item(entity_id, partition_key=tenant)["edges"]
        except CosmosResourceNotFoundError:
            return []


    @_throttle_aware
    def get_entity(self, tenant, entity_id):
        try:
            return self.c["entities"].read_item(entity_id, partition_key=tenant)
        except CosmosResourceNotFoundError:
            return None

    @_throttle_aware
    def get_chunk(self, tenant, chunk_id):
        try:
            return self.c["chunks"].read_item(chunk_id, partition_key=tenant)
        except CosmosResourceNotFoundError:
            return None

    @_throttle_aware
    def all_edges(self, tenant):
        seen, out = set(), []
        for doc in self.c["edges"].query_items("SELECT * FROM c", partition_key=tenant):
            for e in doc["edges"]:
                key = (e["source"], e["relation"], e["target"])
                if e["direction"] == "out" and key not in seen:
                    seen.add(key)
                    out.append(e)
        return out

    @_throttle_aware
    def all_entities(self, tenant):
        return list(self.c["entities"].query_items("SELECT * FROM c", partition_key=tenant))

    @_throttle_aware
    def stats(self, tenant):
        cnt = lambda n: list(self.c[n].query_items("SELECT VALUE COUNT(1) FROM c", partition_key=tenant))[0]
        return {"entities": cnt("entities"), "edges": len(self.all_edges(tenant)),
                "chunks": cnt("chunks"), "communities": cnt("communities")}

import os
from pathlib import Path

os.environ.setdefault("HGR_LLM_PROVIDER", "offline")

import numpy as np
import pytest

from src.config import settings
from src.graph import retrieval
from src.ingestion import pipeline
from src.storage import blob
from src.storage.graph_store import MemoryGraphStore, get_store
from tests.eval.run_eval import evaluate

TENANT_A, TENANT_B = "tenant_a", "tenant_b"


@pytest.fixture(scope="module")
def two_tenants(tmp_path_factory):
    """Tenant A gets the full corpus; tenant B gets only the HIPAA SOP (no drug edges)."""
    only_sop = tmp_path_factory.mktemp("b_docs")
    (only_sop / "hipaa_disha_sop.md").write_text(Path(settings.data_dir, "hipaa_disha_sop.md").read_text())
    pipeline.build(TENANT_A, settings.data_dir, verbose=False)
    pipeline.build(TENANT_B, str(only_sop), verbose=False)
    return TENANT_A, TENANT_B


def test_tenant_isolation_no_cross_tenant_reads(two_tenants):
    a, b = two_tenants
    store = get_store()
    assert store.stats(a)["edges"] > 0
    assert store.neighbors(b, "RXN:1114195") == []              # drug edges live only in tenant A
    res = retrieval.traverse(b, ["RXN:1114195"], max_hops=3)
    assert res["edges"] == []
    q = np.ones(768, dtype=np.float32) / np.sqrt(768)
    b_docs = {c["doc_id"] for c, _ in store.vector_search(b, "chunk", q, 100)}
    assert b_docs == {"hipaa_disha_sop"}                        # nothing from tenant A's other documents leaks in
    assert len({c["doc_id"] for c, _ in store.vector_search(a, "chunk", q, 100)}) > 1


def test_snapshot_round_trip(two_tenants, tmp_path):
    a, _ = two_tenants
    src = get_store()
    src.save(a, str(tmp_path))
    fresh = MemoryGraphStore()
    assert fresh.load(a, str(tmp_path))
    assert fresh.stats(a) == src.stats(a)
    vec = src.get_entity(a, "RXN:11289")["embedding"]
    hit, score = fresh.vector_search(a, "entity", np.asarray(vec, dtype=np.float32), 1)[0]
    assert hit["id"] == "RXN:11289" and score == pytest.approx(1.0, abs=1e-4)
    assert not MemoryGraphStore().load("missing_tenant", str(tmp_path))


def test_vectors_exist_at_all_three_levels(two_tenants):
    a, _ = two_tenants
    store = get_store()
    q = np.ones(768, dtype=np.float32) / np.sqrt(768)
    for level in ("entity", "chunk", "community"):
        assert store.vector_search(a, level, q, 1), f"no {level}-level vectors"


def test_ingestion_is_idempotent(two_tenants):
    a, _ = two_tenants
    before = get_store().stats(a)
    pipeline.build(a, settings.data_dir, verbose=False)
    assert get_store().stats(a) == before


def test_blob_disabled_locally(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "blob_connection_string", "")
    assert blob.enabled() is False
    assert blob.upload_file(tmp_path / "x.txt") is False
    assert blob.download_all(str(tmp_path / "out")) == []


class FakeContainer:
    """Minimal stand-in for an azure-cosmos ContainerProxy."""

    def __init__(self):
        self.items: dict[tuple, dict] = {}

    def upsert_item(self, doc):
        self.items[(doc["hospital_tenant_id"], doc["id"])] = doc

    def read_item(self, item, partition_key):
        from azure.cosmos.exceptions import CosmosResourceNotFoundError
        try:
            return self.items[(partition_key, item)]
        except KeyError:
            raise CosmosResourceNotFoundError(message="not found")

    def delete_item(self, item, partition_key):
        del self.items[(partition_key, item)]

    def query_items(self, query, parameters=None, partition_key=None):
        return [d for (t, _), d in self.items.items() if t == partition_key]


def test_cosmos_store_partitions_by_tenant_and_builds_adjacency():
    from src.storage.cosmos import CosmosGraphStore
    store = CosmosGraphStore.__new__(CosmosGraphStore)            # bypass real client construction
    store.c = {n: FakeContainer() for n in ("entities", "chunks", "communities", "edges")}
    edge = {"source": "A", "relation": "TREATS", "target": "B", "weight": 1.0, "provenance": ["c1"]}
    ents = [{"id": "A", "embedding": np.ones(3, dtype=np.float32)}, {"id": "B"}]
    store.upsert("t1", ents, [edge], [], [])
    assert all(k[0] == "t1" for c in store.c.values() for k in c.items)       # every doc carries the partition key
    assert [e["direction"] for e in store.neighbors("t1", "A")] == ["out"]
    assert [e["direction"] for e in store.neighbors("t1", "B")] == ["in"]
    assert store.neighbors("t2", "A") == []                                   # other tenant sees nothing
    assert store.get_entity("t2", "A") is None
    assert store.all_edges("t1") == [{**edge, "direction": "out"}]
    assert isinstance(store.c["entities"].items[("t1", "A")]["embedding"], list)  # JSON-serialisable floats


def test_eval_meets_acceptance_thresholds():
    r = evaluate(build=True)
    assert r["context_recall"] >= 0.90
    assert r["multi_hop_accuracy"] >= 0.88


def test_invalid_tenant_ids_rejected(tmp_path):
    store = MemoryGraphStore()
    for bad in ("../x", "/abs", "a/b", ""):
        with pytest.raises(ValueError):
            store.save(bad, str(tmp_path))
        with pytest.raises(ValueError):
            store.load(bad, str(tmp_path))


def test_blob_download_rejects_path_traversal(tmp_path, monkeypatch):
    class B:  # fake blob listing entry
        def __init__(self, name): self.name = name

    class CC:
        def list_blobs(self): return [B("../escape.md"), B("/abs.md"), B("ok/nested.md"), B("snapshots/s.json")]
        def download_blob(self, name):
            return type("D", (), {"readall": lambda self: b"x"})()

    monkeypatch.setattr(settings, "blob_connection_string", "fake")
    monkeypatch.setattr(blob, "_client", lambda: CC())
    dest = tmp_path / "dest"
    got = blob.download_all(str(dest))
    assert [p.relative_to(dest.resolve()).as_posix() for p in got] == ["ok/nested.md"]
    assert not (tmp_path / "escape.md").exists()


def test_cosmos_upsert_drops_stale_adjacency_docs():
    from src.storage.cosmos import CosmosGraphStore
    store = CosmosGraphStore.__new__(CosmosGraphStore)
    store.c = {n: FakeContainer() for n in ("entities", "chunks", "communities", "edges")}
    e1 = {"source": "A", "relation": "TREATS", "target": "B", "weight": 1.0, "provenance": ["c1"]}
    e2 = {"source": "C", "relation": "TREATS", "target": "D", "weight": 1.0, "provenance": ["c2"]}
    store.upsert("t1", [], [e1, e2], [], [])
    store.upsert("t1", [], [e1], [], [])                 # rebuild without e2
    assert store.neighbors("t1", "C") == [] and store.neighbors("t1", "D") == []
    assert len(store.neighbors("t1", "A")) == 1

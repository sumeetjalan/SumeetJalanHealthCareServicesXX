import os

os.environ.setdefault("HGR_LLM_PROVIDER", "offline")

import pytest

from src.config import settings
from src.graph import retrieval
from src.ingestion import pipeline
from src.ingestion.chunk import chunk_document, count_tokens
from src.ingestion.normalize import get_terminology
from src.storage.graph_store import get_store

TENANT = "test_tenant"


def test_hyperparameter_defaults():
    assert (settings.chunk_size, settings.chunk_overlap, settings.max_hops) == (500, 50, 2)
    assert (settings.prune_top_k, settings.rrf_k) == (15, 60)
    assert (settings.synthesis_temperature, settings.extraction_temperature, settings.cache_threshold) == (0.0, 0.1, 0.94)


def test_chunks_respect_size_and_keep_table_atomic():
    table = "\n".join(["| a | b |", "|---|---|"] + [f"| drug{i} | action{i} |" for i in range(10)])
    text = "## Dosing\n" + ("Filler sentence about clinical policy. " * 60) + "\n\n" + table + "\n\nWarning: major."
    chunks = chunk_document("d", text)
    assert all(c.token_count <= settings.chunk_size + 5 for c in chunks)
    holder = [c for c in chunks if "| drug0 |" in c.text]
    assert holder and all("| drug9 |" in c.text for c in holder)  # table never split
    assert all(c.text.startswith("[Dosing]") for c in chunks)       # header preserved


def test_chunk_overlap_between_consecutive_chunks():
    text = "## S\n" + "\n\n".join(f"Paragraph {i} " + "word " * 120 for i in range(8))
    chunks = chunk_document("d", text)
    assert len(chunks) > 1
    tail = chunks[0].text.split()[-5:]
    assert " ".join(tail) in chunks[1].text


def test_entity_resolution_brand_generic_code():
    t = get_terminology()
    assert t.resolve("Coumadin") == t.resolve("warfarin") == t.resolve("RxNorm 11289") == "RXN:11289"
    assert t.resolve("CKD stage 4") == t.resolve("N18.4") == "ICD:N18.4"
    assert t.resolve("Warfarn") == "RXN:11289"          # fuzzy
    assert t.resolve("nonsense drug xyz") is None


@pytest.fixture(scope="module")
def built():
    pipeline.build(TENANT, settings.data_dir, verbose=False)
    return TENANT


def edge_set(tenant):
    return {(e["source"], e["relation"], e["target"]) for e in get_store().all_edges(tenant)}


def test_extraction_core_triples(built):
    es = edge_set(built)
    assert ("RXN:4450", "INHIBITS_CYP", "ENZ:CYP2C9") in es
    assert ("RXN:11289", "METABOLIZED_BY", "ENZ:CYP2C9") in es
    assert ("RXN:1114195", "REQUIRES_PRIOR_AUTH", "POL:ANTICOAG-07") in es
    assert ("RXN:1114195", "DOSE_ADJUST_FOR", "ICD:N18.4") in es
    assert ("ICD:N18.4", "GOVERNED_BY", "POL:RENAL-03") in es


def test_every_edge_has_provenance_and_chunk_pointers(built):
    store = get_store()
    for e in store.all_edges(built):
        assert e["provenance"]
        for cid in e["provenance"]:
            assert store.get_chunk(built, cid) is not None
    for ent in store.all_entities(built):
        for cid in ent["chunk_ids"]:
            assert ent["id"] in store.get_chunk(built, cid)["entity_ids"]   # bi-directional


def test_two_hop_query_returns_chain_with_provenance(built):
    seeds = [s for s, _ in retrieval.find_seeds(built, "Does rivaroxaban need prior authorization for stage 4 CKD?")]
    assert "RXN:1114195" in seeds
    res = retrieval.traverse(built, ["RXN:1114195"], max_hops=2)
    es = {(e["source"], e["relation"], e["target"]) for e in res["edges"]}
    assert ("RXN:1114195", "REQUIRES_PRIOR_AUTH", "POL:ANTICOAG-07") in es
    assert ("ICD:N18.4", "GOVERNED_BY", "POL:RENAL-03") in es      # reached at hop 2
    assert all(e["provenance"] for e in res["edges"])


def test_hop_radius_and_topk_pruning(built):
    one = retrieval.traverse(built, ["RXN:11289"], max_hops=1)
    three = retrieval.traverse(built, ["RXN:11289"], max_hops=3)
    assert max(e["hop"] for e in one["edges"]) == 1
    assert len(three["edges"]) >= len(one["edges"])
    assert len(retrieval.traverse(built, ["RXN:11289"], max_hops=3, top_k=2)["edges"]) <= 2


def test_rrf_scores():
    s = retrieval.rrf([["a", "b"], ["b", "a"]], k=60)
    assert s["a"] == s["b"] == pytest.approx(1 / 61 + 1 / 62)

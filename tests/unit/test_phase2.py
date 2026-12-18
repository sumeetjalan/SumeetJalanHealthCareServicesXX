import json
import os
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("HGR_LLM_PROVIDER", "offline")

import numpy as np
import pytest

from src.config import settings
from src.graph import builder
from src.graph.evidence import CITATION_RE
from src.graph.nodes import core
from src.ingestion import pipeline
from src.mcp_servers import client as mcp
from src.optimization import cache as cachemod
from src.optimization.code_graph import build_index, dependencies
from src.optimization.tokens import ledger, reduction_pct
from src.runtime import runtime
from src.tools import citation_verifier, multi_hop_subgraph_retriever, phi_redaction_scrubber
from src.tools.phi import contains_phi, redact

T = "test_tenant"
Q_PA = "Does rivaroxaban need prior authorization for stage 4 CKD, and which renal policy applies?"


@pytest.fixture(scope="module", autouse=True)
def built():
    pipeline.build(T, settings.data_dir, verbose=False)


# ---------------- PHI ----------------
@pytest.mark.parametrize("text,label", [
    ("SSN 123-45-6789 on file", "SSN"), ("call 415-555-0199 now", "PHONE"), ("MRN: AB123456 admitted", "MRN"),
    ("mail jane.doe@example.org", "EMAIL"), ("seen on 2024-03-15", "DATE"), ("Patient: John Smith has", "PATIENT_NAME"),
    ("DOB: 03/15/1980", "DOB")])
def test_phi_redaction_patterns(text, label):
    out, counts = redact(text)
    assert label in counts and f"[REDACTED_{label}]" in out and contains_phi(text)


def test_phi_clean_text_untouched_and_tool_wrapper():
    clean = "Rivaroxaban requires prior authorization under ANTICOAG-07 for CKD stage 4."
    assert redact(clean) == (clean, {})
    assert "123-45-6789" not in phi_redaction_scrubber.invoke({"text": "SSN 123-45-6789"})


# ---------------- citation verifier ----------------
EVID = [{"kind": "edge", "doc_id": "formulary", "id": "E1", "text": "rivaroxaban requires prior auth Anticoagulant Policy ANTICOAG-07"}]


def verify(claim):
    return citation_verifier.invoke({"claim": claim, "subgraph_context": EVID})


def test_citation_verifier_cases():
    assert verify("Rivaroxaban requires prior authorization under ANTICOAG-07 [Source: formulary | E1]")["supported"]
    assert verify("Rivaroxaban requires prior authorization")["reason"] == "no_citation"
    assert verify("Rivaroxaban requires prior authorization [Source: formulary | E99]")["reason"] == "unknown_source"
    assert verify("Aspirin cures migraines and heals quickly always [Source: formulary | E1]")["reason"] == "low_overlap"


# ---------------- caches ----------------
def vec(i, n=16):
    v = np.zeros(n, dtype=np.float32)
    v[i] = 1.0
    return v


def test_semantic_cache_threshold_tenant_and_hops():
    c = cachemod.SemanticCache(cachemod._MemoryBackend(), threshold=0.94, ttl=60)
    c.store("A", "q", vec(0), {"answer": "x"}, hops=2)
    near = vec(0) * 1.0 + 0.05 * vec(1)                     # cosine ~0.9988
    far = vec(0) + 0.5 * vec(1)                             # cosine ~0.894
    assert c.lookup("A", near)["answer"] == "x"
    assert c.lookup("A", far) is None
    assert c.lookup("B", vec(0)) is None                     # tenant isolation
    assert c.lookup("A", vec(0), min_hops=3) is None         # shallower answer is not served for a deeper request
    assert 0 < c.hit_ratio < 1


def test_semantic_cache_ttl_expiry():
    c = cachemod.SemanticCache(cachemod._MemoryBackend(), ttl=-1)
    c.store("A", "q", vec(0), {"answer": "x"}, hops=1)
    assert c.lookup("A", vec(0)) is None


class FakeRedis:
    def __init__(self): self.kv, self.sets = {}, {}
    def set(self, k, v, ex=None): self.kv[k] = v
    def get(self, k): return self.kv.get(k)
    def sadd(self, k, v): self.sets.setdefault(k, set()).add(v)
    def smembers(self, k): return set(self.sets.get(k, set()))
    def srem(self, k, v): self.sets.get(k, set()).discard(v)
    def scan_iter(self, pat):
        import fnmatch
        return [k for k in list(self.kv) + list(self.sets) if fnmatch.fnmatch(k, pat)]
    def delete(self, k): self.kv.pop(k, None); self.sets.pop(k, None)


def test_redis_backend_same_behaviour():
    r = FakeRedis()
    c = cachemod.SemanticCache(cachemod._RedisBackend(r), threshold=0.94, ttl=60)
    c.store("A", "q", vec(2), {"answer": "y"}, hops=2)
    assert c.lookup("A", vec(2))["answer"] == "y" and c.lookup("B", vec(2)) is None
    r.kv.clear()                                             # simulate TTL expiry of the value key
    assert c.lookup("A", vec(2)) is None and not r.sets["idx:sc:A"]


def test_subgraph_tool_caches_and_respects_sre_hop_cap():
    args = {"seed_entities": ["RXN:1114195"], "max_hops": 3, "tenant": T}
    first = multi_hop_subgraph_retriever.invoke(args)
    assert first["hops_used"] == 3 and not first["subgraph_cache_hit"]
    assert multi_hop_subgraph_retriever.invoke(args)["subgraph_cache_hit"]
    runtime.hop_cap = 1
    capped = multi_hop_subgraph_retriever.invoke(args)
    assert capped["hops_used"] == 1 and max(e["hop"] for e in capped["edges"]) == 1
    assert all(e["provenance"] for e in capped["edges"])


# ---------------- code graph ----------------
def test_code_graph_index_and_dependencies(tmp_path):
    idx = build_index(".")
    assert "src.graph.builder" in idx["modules"]
    deps = dependencies(idx, "src.graph.builder")
    assert "src.graph.nodes.core" in deps and "src.optimization.cache" in deps
    assert "builder" not in json.dumps(idx["modules"]["src.runtime"]["internal_imports"])


# ---------------- end-to-end graph ----------------
def test_end_to_end_cited_answer_then_cache_hit():
    r1 = builder.run_query(Q_PA, T)
    assert not r1["cache_hit"] and r1["faithfulness"] == 1.0 and r1["dropped_claims"] == 0
    assert "ANTICOAG-07" in r1["answer"] and "RENAL-03" in r1["answer"]
    claims = [l for l in r1["answer"].splitlines() if l.strip()]
    assert all(CITATION_RE.search(l) for l in claims)                          # 100% inline citation coverage
    assert {"guard", "cache_lookup", "retrieve", "prune", "synthesize", "verify", "finalize"} <= set(r1["stages_ms"])
    r2 = builder.run_query(Q_PA, T)
    assert r2["cache_hit"] and r2["answer"] == r1["answer"] and r2["tokens"]["optimized_tokens"] == 0
    assert builder.run_query(Q_PA, "tenant_without_data")["cache_hit"] is False   # cache never crosses tenants


def test_diagnosis_and_prescription_requests_refused_and_not_cached():
    r = builder.run_query("What dose of warfarin should I prescribe for my patient?", T)
    assert r["blocked"] and "can't provide diagnoses" in r["answer"] and not r["tokens"]
    assert not builder.run_query("What dose of warfarin should I prescribe for my patient?", T)["cache_hit"]


def test_circuit_open_serves_cache_or_degrades():
    builder.run_query(Q_PA, T)
    runtime.cache_only = True
    assert builder.run_query(Q_PA, T)["cache_hit"]
    d = builder.run_query("Which enzyme metabolizes warfarin?", T)
    assert d["degraded"] and "degraded mode" in d["answer"] and not d["tokens"]


def test_llm_failure_is_reported_not_cached(monkeypatch):
    class Boom:
        name = "boom"
        def invoke(self, _): raise TimeoutError("429")
    monkeypatch.setattr(core, "get_llm", lambda: Boom())
    r = builder.run_query("Which enzyme metabolizes warfarin?", T)
    assert r["error"] == "TimeoutError" and "temporarily unavailable" in r["answer"]
    monkeypatch.undo()
    assert not builder.run_query("Which enzyme metabolizes warfarin?", T)["cache_hit"]


def test_unsupported_claims_trigger_one_retry_with_more_hops_then_are_dropped(monkeypatch):
    class Liar:
        name = "liar"
        def invoke(self, _):
            return SimpleNamespace(content="- Warfarin cures every disease instantly [Source: made_up | X1]")
    monkeypatch.setattr(core, "get_llm", lambda: Liar())
    r = builder.run_query("Which enzyme metabolizes warfarin?", T, max_hops=1)
    assert r["retries"] == 1 and r["hops"] == 2                                 # one retry, radius widened 1 -> 2
    assert r["answer"] == core.INSUFFICIENT and r["dropped_claims"] == 1
    assert not builder.run_query("Which enzyme metabolizes warfarin?", T, max_hops=1)["cache_hit"]


def test_unsupported_claims_dropped_even_when_no_retry_possible(monkeypatch):
    class Liar:
        name = "liar"
        def invoke(self, _):
            return SimpleNamespace(content="- Warfarin cures every disease instantly [Source: made_up | X1]")
    monkeypatch.setattr(core, "get_llm", lambda: Liar())
    r = builder.run_query("Which enzyme metabolizes warfarin?", T, max_hops=3)     # hops already at the maximum
    assert r["retries"] == 0 and r["answer"] == core.INSUFFICIENT
    runtime.hop_cap = 1                                                          # SRE throttle makes widening impossible
    r = builder.run_query("Which enzyme metabolizes warfarin?", T, max_hops=2)
    assert r["retries"] == 0 and "cures every disease" not in r["answer"]


def test_cache_entries_never_store_raw_query():
    q = "Patient: Jane Roe SSN 123-45-6789 on warfarin, which enzyme metabolizes it?"
    builder.run_query(q, T)
    dump = json.dumps(list(cachemod._get_backend()._d.get(f"sc:{T}", {}).values()))
    assert "123-45-6789" not in dump and "Jane Roe" not in dump


def test_tenant_is_hidden_from_llm_tool_schema():
    props = multi_hop_subgraph_retriever.tool_call_schema.model_json_schema()["properties"]
    assert "tenant" not in props and {"seed_entities", "max_hops"} <= set(props)


def test_redis_clear_only_touches_own_keys():
    r = FakeRedis()
    r.kv["session:abc"] = "keep"
    c = cachemod.SemanticCache(cachemod._RedisBackend(r), ttl=60)
    c.store("A", "q", vec(0), {"answer": "x"}, hops=1)
    c.b.clear()
    assert r.kv == {"session:abc": "keep"}


def test_phi_scrub_node_redacts_final_answer():
    out = core.scrub_phi({"answer": "Patient: Jane Roe, SSN 123-45-6789 uses warfarin."})
    assert "123-45-6789" not in out["answer"] and out["phi_redactions"]["SSN"] == 1


# ---------------- token optimization ----------------
def test_token_reduction_logged_pruning_and_cache():
    queries = [q["query"] for q in json.loads((Path(__file__).resolve().parents[1] / "eval" / "queries.json").read_text())]
    for q in queries:
        r = builder.run_query(q, T)
        assert r["tokens"]["optimized_tokens"] <= r["tokens"]["baseline_tokens"]
    prune_only = ledger.summary()["pruning"]["reduction_pct"]
    assert prune_only > 10                                                        # pruning alone, no cache help
    for q in queries:                                                             # repeat traffic is served from cache
        assert builder.run_query(q, T)["cache_hit"]
    s = ledger.summary()
    assert s["cache"]["reduction_pct"] == 100.0
    assert s["overall"]["reduction_pct"] >= 40.0                                  # KPI 5 on a 50%-repeat workload
    assert reduction_pct(200, 100) == 50.0 and reduction_pct(0, 0) == 0.0


# ---------------- real MCP over stdio ----------------
def test_mcp_servers_over_real_stdio_sessions():
    ents = mcp.call("clinical-terminology", "resolve_entities", {"text": "Coumadin with CKD stage 4"}, mode="stdio")
    assert {e["id"] for e in ents} >= {"RXN:11289", "ICD:N18.4"}
    code = mcp.call("clinical-terminology", "lookup_code", {"code_or_name": "N18.4"}, mode="stdio")
    assert code["found"] and code["id"] == "ICD:N18.4"
    assert mcp.call("telemetry-store", "query_incidents", {"limit": 1}, mode="stdio") is not None
    one = mcp.call("clinical-terminology", "resolve_entities", {"text": "warfarin"}, mode="stdio")
    assert isinstance(one, list) and [e["id"] for e in one] == ["RXN:11289"]        # single result stays a list
    assert mcp.call("clinical-terminology", "resolve_entities", {"text": "nothing here"}, mode="stdio") == []
    with pytest.raises(KeyError):
        mcp.call("clinical-terminology", "nope", {})

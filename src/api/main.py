"""FastAPI service: query endpoint, health/metrics, graph + telemetry views and the static UI.

    uvicorn src.api.main:app --host 0.0.0.0 --port 8000

`/query` is a plain `def` so FastAPI runs the (blocking) LangGraph pipeline in its threadpool.
"""
from __future__ import annotations

import threading
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from src import telemetry
from src.agents import observability
from src.agents.sre import sre
from src.config import settings
from src.graph.builder import build_graph, run_query
from src.optimization import cache as cachemod
from src.optimization.tokens import ledger
from src.runtime import runtime
from src.storage.graph_store import _TENANT_RE, MemoryGraphStore, get_store

UI_DIR = Path(__file__).resolve().parent.parent / "ui"


class QueryRequest(BaseModel):
    query: str = Field(min_length=1, max_length=2000)
    tenant: str | None = Field(default=None, pattern=_TENANT_RE.pattern)
    max_hops: int | None = Field(default=None, ge=1, le=3)


class _Counters:
    def __init__(self):
        self.lock = threading.Lock()
        self.requests: dict[str, int] = {}
        self.errors = 0
        self.latency_sum = 0.0
        self.buckets = {b: 0 for b in (50, 100, 250, 500, 1000, 2500, 5000)}
        self.inflight = 0
        self.query_inflight = 0
        self.shed = 0

    def observe(self, path: str, status: int, ms: float) -> None:
        with self.lock:
            self.requests[path] = self.requests.get(path, 0) + 1
            self.errors += status >= 500
            if path == "/query":
                self.latency_sum += ms
                for b in self.buckets:
                    self.buckets[b] += ms <= b


counters = _Counters()
_loaded: set[str] = set()
_load_lock = threading.Lock()


def ensure_tenant(tenant: str) -> bool:
    """Make sure the tenant's graph is in the store (snapshot first, then build from the seed corpus for the default
    tenant). Returns False for an unknown tenant: there is no cross-tenant fallback."""
    if tenant in _loaded:
        return True
    with _load_lock:
        store = get_store()
        if store.stats(tenant)["entities"] == 0:
            if isinstance(store, MemoryGraphStore) and store.load(tenant):
                pass
            elif tenant == settings.default_tenant:
                from src.ingestion import pipeline
                pipeline.build(tenant, settings.data_dir, verbose=False)
            else:
                return False
        _loaded.add(tenant)
    return True


@asynccontextmanager
async def lifespan(app: FastAPI):
    ensure_tenant(settings.default_tenant)
    build_graph()                                  # compile once, outside the first request
    from src.ingestion.embed import get_embedder   # load + warm the embedding model so the first user request
    get_embedder().embed(["warm-up"], query=True)  # does not pay a ~10 s cold start (bypasses the query-vector cache)
    yield
    observability.flush()


app = FastAPI(title="Healthcare Graph RAG", version="1.0", lifespan=lifespan)


@app.middleware("http")
async def timing(request: Request, call_next):
    rid, t0 = uuid.uuid4().hex[:12], time.perf_counter()
    is_query = request.url.path == "/query"
    with counters.lock:
        if is_query and 0 < settings.max_inflight_queries <= counters.query_inflight:
            counters.shed += 1
            shed = True
        else:
            shed = False
            counters.inflight += 1
            counters.query_inflight += is_query
    if shed:                                       # admission control: fail fast instead of queueing into timeouts
        sre.record_signal("overload_shed")
        counters.observe("/query", 503, 0.0)
        return JSONResponse({"detail": "overloaded, retry shortly", "request_id": rid}, status_code=503,
                            headers={"Retry-After": "1"})
    try:
        resp = await call_next(request)
    except Exception:
        with counters.lock:
            counters.inflight -= 1
            counters.query_inflight -= is_query
        counters.observe(request.url.path, 500, (time.perf_counter() - t0) * 1000)
        return JSONResponse({"detail": "internal error", "request_id": rid}, status_code=500)
    ms = (time.perf_counter() - t0) * 1000
    with counters.lock:
        counters.inflight -= 1
        counters.query_inflight -= is_query
    counters.observe(request.url.path if request.url.path in ("/query", "/health", "/metrics") else "other", resp.status_code, ms)
    resp.headers["X-Request-ID"], resp.headers["X-Process-Time-ms"] = rid, f"{ms:.1f}"
    return resp


@app.post("/query")
def query(req: QueryRequest) -> dict:
    tenant = req.tenant or settings.default_tenant
    if not ensure_tenant(tenant):
        raise HTTPException(404, f"unknown tenant")
    return run_query(req.query, tenant, req.max_hops)


@app.get("/health")
def health():
    ok = ensure_tenant(settings.default_tenant)
    body = {"status": "ok" if ok else "unavailable", "breaker": runtime.breaker, "hop_cap": runtime.hop_cap,
            "store": settings.store_backend, "llm": settings.llm_provider, "mcp_mode": settings.mcp_mode,
            "graph": get_store().stats(settings.default_tenant)}
    return JSONResponse(body, status_code=200 if ok else 503)


@app.get("/metrics", response_class=PlainTextResponse)
def metrics() -> str:
    snap, tok, sem = sre.snapshot(), ledger.summary(), cachemod.get_semantic_cache()
    c = counters
    L = ["# TYPE hgr_http_requests_total counter"]
    with c.lock:
        L += [f'hgr_http_requests_total{{path="{p}"}} {n}' for p, n in sorted(c.requests.items())]
        L += ["# TYPE hgr_http_errors_total counter", f"hgr_http_errors_total {c.errors}",
              "# TYPE hgr_inflight gauge", f"hgr_inflight {c.inflight}",
              "# TYPE hgr_queries_shed_total counter", f"hgr_queries_shed_total {c.shed}", "# TYPE hgr_query_latency_ms histogram"]
        L += [f'hgr_query_latency_ms_bucket{{le="{b}"}} {n}' for b, n in c.buckets.items()]
        L += [f'hgr_query_latency_ms_sum {c.latency_sum:.1f}', f'hgr_query_latency_ms_count {c.requests.get("/query", 0)}']
    L += ["# TYPE hgr_sre_p95_ms gauge", f"hgr_sre_p95_ms {snap['p95_ms']}",
          f"hgr_sre_hop_cap {snap['hop_cap']}", f"hgr_sre_breaker_open {int(snap['breaker'] == 'open')}",
          f"hgr_sre_fallback_model {int(snap['fallback_model'])}", f"hgr_sre_error_rate {snap['error_rate']}",
          f"hgr_semantic_cache_hit_ratio {sem.hit_ratio:.4f}", f"hgr_semantic_cache_hits {sem.hits}",
          f"hgr_token_reduction_pct_overall {tok['overall']['reduction_pct']}",
          f"hgr_token_reduction_pct_pruning {tok['pruning']['reduction_pct']}"]
    return "\n".join(L) + "\n"


@app.get("/kpis")
def kpis():
    return observability.kpi_snapshot()


@app.get("/sre")
def sre_status():
    return {**sre.snapshot(), "incidents": telemetry.read("incidents", 10)}


@app.get("/telemetry/traces")
def traces(limit: int = Query(50, ge=1, le=500)):
    return telemetry.read("traces", limit)


@app.get("/rca", response_class=PlainTextResponse)
def rca_report():
    p = Path(settings.rca_report_path)
    return p.read_text(encoding="utf-8") if p.exists() else "No RCA report yet."


@app.get("/graph/{tenant}")
def graph(tenant: str):
    if not _TENANT_RE.match(tenant) or not ensure_tenant(tenant):
        raise HTTPException(404, "unknown tenant")
    store = get_store()
    return {"nodes": [{"id": e["id"], "name": e["name"], "type": e["type"]} for e in store.all_entities(tenant)],
            "links": [{"source": e["source"], "target": e["target"], "relation": e["relation"], "weight": e["weight"]}
                      for e in store.all_edges(tenant)]}


@app.get("/dag")
def dag():
    g = build_graph().get_graph()
    return {"nodes": [{"id": n} for n in g.nodes],
            "edges": [{"source": e.source, "target": e.target, "conditional": bool(e.conditional)} for e in g.edges]}


@app.get("/", include_in_schema=False)
def index():
    return FileResponse(UI_DIR / "index.html")


app.mount("/ui", StaticFiles(directory=UI_DIR), name="ui")

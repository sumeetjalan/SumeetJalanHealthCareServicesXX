"""Semantic answer cache + 2-hop subgraph cache.

Backends share one interface: in-process (default) or Redis (`HGR_REDIS_URL`). Everything is
tenant-scoped: a lookup can never return another tenant's entry. Only final, scrubbed, verified
answers are stored (see graph/nodes/finalize.py) so PHI and refusals never enter the cache.
"""
from __future__ import annotations

import json
import threading
import time
import uuid

import numpy as np

from src.config import settings


def _cos(a: np.ndarray, b: np.ndarray) -> float:
    d = float(np.linalg.norm(a) * np.linalg.norm(b))
    return float(a @ b) / d if d else 0.0


class _MemoryBackend:
    def __init__(self):
        self._d: dict[str, dict[str, tuple[float, str]]] = {}   # bucket -> id -> (expires_at, json)
        self._lock = threading.Lock()

    def put(self, bucket: str, key: str, value: str, ttl: int) -> None:
        with self._lock:
            self._d.setdefault(bucket, {})[key] = (time.time() + ttl, value)

    def get(self, bucket: str, key: str) -> str | None:
        with self._lock:
            exp_v = self._d.get(bucket, {}).get(key)
            if exp_v and exp_v[0] > time.time():
                return exp_v[1]
            if exp_v:
                del self._d[bucket][key]
        return None

    def scan(self, bucket: str) -> list[str]:
        now = time.time()
        with self._lock:
            live = {k: v for k, v in self._d.get(bucket, {}).items() if v[0] > now}
            self._d[bucket] = live
            return [v[1] for v in live.values()]

    def clear(self) -> None:
        with self._lock:
            self._d.clear()


class _RedisBackend:
    """One key per entry (`bucket:key`, native TTL) plus a per-bucket index set."""

    def __init__(self, client):
        self.r = client

    def put(self, bucket, key, value, ttl):
        self.r.set(f"{bucket}:{key}", value, ex=max(int(ttl), 1))
        self.r.sadd(f"idx:{bucket}", key)

    def get(self, bucket, key):
        v = self.r.get(f"{bucket}:{key}")
        return v.decode() if isinstance(v, bytes) else v

    def scan(self, bucket):
        out = []
        for k in self.r.smembers(f"idx:{bucket}"):
            k = k.decode() if isinstance(k, bytes) else k
            v = self.get(bucket, k)
            if v is None:
                self.r.srem(f"idx:{bucket}", k)       # expired
            else:
                out.append(v)
        return out

    def clear(self):
        for pattern in ("sc:*", "sg:*", "idx:*"):      # only this app's keys; never FLUSH a shared Redis
            for k in self.r.scan_iter(pattern):
                self.r.delete(k)


class SemanticCache:
    """Cosine-similarity answer cache, tenant-scoped.

    In-process backend: a per-tenant numpy matrix of unit vectors, so a lookup is one matrix-vector product
    (the previous design JSON-decoded every stored 768-float vector on every request, which made lookup cost grow
    with the number of cached answers and dominated latency under load). Entries expire by TTL and each tenant is
    capped at `cache_max_entries` (oldest evicted first).
    Redis backend: entries live in Redis (shared across replicas) and lookups scan them.
    """

    def __init__(self, backend, threshold: float | None = None, ttl: int | None = None):
        self.b = backend
        self.threshold = settings.cache_threshold if threshold is None else threshold
        self.ttl = settings.cache_ttl_seconds if ttl is None else ttl
        self.hits = self.misses = 0
        self._local = isinstance(backend, _MemoryBackend)
        self._lock = threading.Lock()
        self._idx: dict[str, dict] = {}        # tenant -> {"mat": (n,d) float32, "hops": [...], "exp": [...], "payload": [...]}

    @staticmethod
    def _bucket(tenant: str) -> str:
        return f"sc:{tenant}"

    @staticmethod
    def _unit(vec) -> np.ndarray:
        v = np.asarray(vec, dtype=np.float32)
        n = float(np.linalg.norm(v))
        return v / n if n else v

    def lookup(self, tenant: str, vec: np.ndarray, min_hops: int = 1) -> dict | None:
        """Best entry with cosine >= threshold computed under the same tenant and answered with >= min_hops."""
        best, best_s = (self._lookup_local if self._local else self._lookup_scan)(tenant, vec, min_hops)
        if best is not None and best_s >= self.threshold:
            self.hits += 1
            return {**best, "cache_similarity": round(best_s, 4)}
        self.misses += 1
        return None

    def _lookup_local(self, tenant, vec, min_hops):
        with self._lock:                        # snapshot references only; the matrix is replaced, never mutated in place
            ix = self._idx.get(tenant)
            if not ix or not len(ix["payload"]):
                return None, -1.0
            mat, hops, exp, payload = ix["mat"], ix["hops"], ix["exp"], ix["payload"]
        now = time.time()
        sims = mat @ self._unit(vec)
        ok = (np.asarray(hops) >= min_hops) & (np.asarray(exp) > now)
        if not ok.any():
            return None, -1.0
        sims = np.where(ok, sims, -2.0)
        i = int(np.argmax(sims))
        return payload[i], float(sims[i])

    def _lookup_scan(self, tenant, vec, min_hops):
        best, best_s = None, -1.0
        for raw in self.b.scan(self._bucket(tenant)):
            e = json.loads(raw)
            if e["hops"] < min_hops:
                continue
            s = _cos(np.asarray(e["vec"], dtype=np.float32), vec)
            if s > best_s:
                best, best_s = e["payload"], s
        return best, best_s

    def store(self, tenant: str, query: str, vec: np.ndarray, payload: dict, hops: int) -> None:
        if not self._local:
            entry = {"vec": [float(x) for x in vec], "payload": payload, "hops": hops}
            self.b.put(self._bucket(tenant), uuid.uuid4().hex, json.dumps(entry, default=str), self.ttl)
            return
        now, row = time.time(), self._unit(vec)[None, :]
        with self._lock:
            ix = self._idx.get(tenant) or {"mat": np.empty((0, row.shape[1]), np.float32), "hops": [], "exp": [], "payload": []}
            keep = [i for i, e in enumerate(ix["exp"]) if e > now]               # drop expired
            keep = keep[-(settings.cache_max_entries - 1):] if settings.cache_max_entries > 0 else keep
            self._idx[tenant] = {"mat": np.vstack([ix["mat"][keep], row]),
                                 "hops": [ix["hops"][i] for i in keep] + [hops],
                                 "exp": [ix["exp"][i] for i in keep] + [now + self.ttl],
                                 "payload": [ix["payload"][i] for i in keep] + [payload]}

    @property
    def hit_ratio(self) -> float:
        n = self.hits + self.misses
        return self.hits / n if n else 0.0


class SubgraphCache:
    """Caches traversal results keyed by (tenant, sorted seeds, hops, top_k)."""

    def __init__(self, backend, ttl: int | None = None):
        self.b = backend
        self.ttl = settings.subgraph_ttl_seconds if ttl is None else ttl
        self.hits = self.misses = 0

    @staticmethod
    def _key(seeds, hops, top_k) -> str:
        return f"{'|'.join(sorted(seeds))}#{hops}#{top_k}"

    def get(self, tenant: str, seeds, hops: int, top_k: int) -> dict | None:
        v = self.b.get(f"sg:{tenant}", self._key(seeds, hops, top_k))
        if v is None:
            self.misses += 1
            return None
        self.hits += 1
        return json.loads(v)

    def put(self, tenant: str, seeds, hops: int, top_k: int, result: dict) -> None:
        self.b.put(f"sg:{tenant}", self._key(seeds, hops, top_k), json.dumps(result, default=str), self.ttl)


_backend = None
_semantic: SemanticCache | None = None
_subgraph: SubgraphCache | None = None


def _get_backend():
    global _backend
    if _backend is None:
        if settings.redis_url:
            import redis
            _backend = _RedisBackend(redis.Redis.from_url(settings.redis_url))
        else:
            _backend = _MemoryBackend()
    return _backend


def get_semantic_cache() -> SemanticCache:
    global _semantic
    if _semantic is None:
        _semantic = SemanticCache(_get_backend())
    return _semantic


def get_subgraph_cache() -> SubgraphCache:
    global _subgraph
    if _subgraph is None:
        _subgraph = SubgraphCache(_get_backend())
    return _subgraph


def reset_caches() -> None:
    """Test/ops helper: drop all entries and counters."""
    global _semantic, _subgraph
    _get_backend().clear()
    _semantic = _subgraph = None

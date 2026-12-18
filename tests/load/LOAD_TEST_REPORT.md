# Load test report (Phase 4)

**These are LOCAL results, not Azure results.** One uvicorn worker, offline extractive LLM, in-memory store, on a 4-core
VM that also ran k6. No Azure deployment has been made (no Azure credentials or `az` CLI in this environment), so
**KPI 4 (P95 < 2,500 ms at 1,000 VU on the live endpoint) is NOT demonstrated.** JMeter is not installed here; `jmeter_plan.jmx`
is well-formed XML but has never been executed.

## Final k6 run (`k6_stress_test.js`, full profile 50 → 500 → 1,000 VU, 6.5 min, 70% repeat queries)

| Metric | Value |
|---|---|
| Requests | 88,713 (225 req/s offered) |
| Served (HTTP 200) | 6,197 (7.0%), about 16 req/s |
| Shed by admission control (503) | 82,459 (93.0%) |
| P95, all `/query` responses incl. 503 | 2,932 ms (misleading: 503s return instantly) |
| P95, served requests only | 7,965 ms; median 3,848 ms |
| Cache hit rate (served) | 93% |
| Breaker | opened under sustained overload and cycled open / half-open / open for the rest of the run |
| Thresholds | **all failed**: P95 < 2,500 ms, cache-hit P95 < 400 ms, error rate < 1% |

Artifacts: `results/k6_summary.json`, `results/k6_report.html`, `results/k6_console.txt`.
`results/run1_no_admission_control/` is the first run before the fixes below: 40.7% failed, P95 30 s (timeouts), and the SRE
agent never reacted.

## What the first run exposed and what was changed

| Finding | Change |
|---|---|
| Semantic cache lookup JSON-decoded every stored 768-float vector per request; cost grew with cache size | numpy matrix index per tenant, TTL expiry, `cache_max_entries` cap (`src/optimization/cache.py`) |
| First request paid ~10 s embedding-model cold start | model loaded and warmed in the API lifespan |
| Requests queued in the threadpool until the client timed out; SRE only sees in-pipeline time, so it never reacted | admission control (`max_inflight_queries`, default 64): 503 + `Retry-After`; shed events feed SRE, which opens the breaker on sustained overload; RCA names capacity saturation |

Tests added in `tests/unit/test_phase3.py`; full suite: 112 passed.

## Why local numbers are poor and what is still open

- Uncached queries cost ~100 ms of CPU each for bge embedding; this box manages ~14 per second. Under heavy load that backlog also
  slows cache hits (hit latency tracked the encode backlog). Bounding concurrent encodes made served requests slower
  (cache-hit P95 13.9 s vs 7.5 s), so it was reverted.
- The default in-flight cap (64) is too high for this box's ~16 req/s: by Little's law served latency is about cap / throughput.
  It should be sized per replica from the Azure run.
- Needed to close KPI 4: deploy with `infra/deploy_azure.sh` (multiple replicas, shared Redis cache), a dedicated or quantised
  embedding path, then run both k6 and JMeter against the live URL from a separate load-generator machine.
- The breaker open during the spike **was observed locally** (health watcher in the k6 console), not on Azure.

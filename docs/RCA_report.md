# Root Cause Analysis: breaker_open (critical)

- **Generated:** 2026-12-18 06:46:02 UTC
- **Incident id:** 78503f92
- **Trigger:** Circuit breaker opened: sustained overload: 500 requests shed by admission control in 10s (queueing, not service time, is the bottleneck)
- **SRE actions taken:** breaker=open, cache_only=True
- **Most likely root cause:** Capacity saturation: request queueing beyond what one replica can serve (confidence: high; rule-based correlation, not an LLM judgement)

## Impact

- Requests analysed: 200; error rate 0.0%; P95 1573.6 ms; cache hit ratio 96%
- Mean faithfulness: 1.0; mean entity coverage: 1.0
- Hop distribution: {1: 200}; fallback-model responses: 0

## Stage latency (ms)

| Stage | Mean | P95 | Share of mean |
|---|---|---|---|
| cache_lookup | 337.0 | 1558.3 | 81.4% |
| prune | 52.5 | 52.5 | 12.7% |
| retrieve | 14.8 | 14.8 | 3.6% |
| synthesize | 4.5 | 4.5 | 1.1% |
| guard | 3.6 | 21.9 | 0.9% |
| sre_check | 0.6 | 1.0 | 0.1% |
| scrub_phi | 0.4 | 0.4 | 0.1% |
| verify | 0.4 | 0.4 | 0.1% |
| finalize | 0.0 | 0.1 | 0.0% |

## Ranked causes and remediation

### 1. Capacity saturation: request queueing beyond what one replica can serve (score 0.9)

Evidence:
- Circuit breaker opened: sustained overload: 500 requests shed by admission control in 10s (queueing, not service time, is the bottleneck)
- service-time P95 1573.6 ms is measured inside the pipeline and excludes queue wait, so client-side latency is far higher than this figure
- largest pipeline stage by mean time: 'cache_lookup'; cache hit ratio 96%

Remediation:
1. Scale out: raise min/max replicas and lower the HTTP-concurrency scale rule so new replicas start earlier.
2. Move query embedding (bge on CPU, ~100 ms per uncached query) to a dedicated/quantised/GPU endpoint.
3. Share the semantic cache across replicas (HGR_REDIS_URL) so repeat queries do not re-embed or re-retrieve.
4. Keep admission control on (HGR_MAX_INFLIGHT_QUERIES): shedding fast with 503 + Retry-After beats timeouts.

### 2. Query embedding / semantic-cache lookup dominates (score 0.81)

Evidence:
- stage 'cache_lookup' accounts for 81.4% of mean request time (mean 337.0 ms, p95 1558.3 ms)
- overall P95 1573.6 ms vs threshold 2500 ms

Remediation:
1. The stage embeds the query (bge on CPU is ~100+ ms): serve embeddings from an ONNX/quantised or GPU model, or a dedicated embedding endpoint.
2. Cap cache entries per tenant and move to a vector-indexed cache (Redis Stack / vector search).

## Slowest query plans

| total ms | hops | seeds | edges | retries |
|---|---|---|---|---|
| 2306.64 | 1 | 3 | 0 | 0 |
| 1966.78 | 1 | 3 | 0 | 0 |
| 1802.46 | 1 | 3 | 0 | 0 |
| 1777.75 | 1 | 3 | 0 | 0 |
| 1661.13 | 1 | 3 | 0 | 0 |

## Recent incidents

- breaker_closed: half-open probe succeeded
- breaker_open: Circuit breaker opened: sustained overload: 500 requests shed by admission control in 10s (queueing, not service time, is the bottleneck)
- breaker_closed: half-open probe succeeded
- breaker_open: Circuit breaker opened: sustained overload: 500 requests shed by admission control in 10s (queueing, not service time, is the bottleneck)
- breaker_closed: half-open probe succeeded
- breaker_open: Circuit breaker opened: sustained overload: 500 requests shed by admission control in 10s (queueing, not service time, is the bottleneck)
- breaker_closed: half-open probe succeeded
- breaker_open: Circuit breaker opened: sustained overload: 500 requests shed by admission control in 10s (queueing, not service time, is the bottleneck)

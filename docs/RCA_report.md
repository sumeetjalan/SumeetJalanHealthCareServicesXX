> **SIMULATED INCIDENT.** Produced by `scripts/simulate_incident.py` using chaos injection (`HGR_CHAOS_LLM_FAIL_RATE=1.0`) against the offline LLM. It demonstrates the SRE -> RCA pipeline; replace with a report from a real incident (Phase 4 load test).

# Root Cause Analysis: breaker_open (critical)

- **Generated:** 2026-12-18 05:15:17 UTC
- **Incident id:** 4ff927b8
- **Trigger:** Circuit breaker opened: error rate 50% over last 20 requests
- **SRE actions taken:** breaker=open, cache_only=True
- **Most likely root cause:** LLM provider rate limiting (HTTP 429) (confidence: high; rule-based correlation, not an LLM judgement)

## Impact

- Requests analysed: 22; error rate 45.5%; P95 345.9 ms; cache hit ratio 36%
- Mean faithfulness: 1.0; mean entity coverage: 1.0
- Hop distribution: {2: 22}; fallback-model responses: 0

## Stage latency (ms)

| Stage | Mean | P95 | Share of mean |
|---|---|---|---|
| cache_lookup | 146.1 | 167.7 | 47.9% |
| retrieve | 140.5 | 220.3 | 46.1% |
| prune | 16.5 | 28.6 | 5.4% |
| guard | 0.5 | 0.9 | 0.2% |
| synthesize | 0.4 | 1.7 | 0.1% |
| finalize | 0.3 | 1.2 | 0.1% |
| scrub_phi | 0.2 | 0.9 | 0.1% |
| verify | 0.1 | 0.4 | 0.0% |
| sre_check | 0.1 | 0.4 | 0.0% |

## Ranked causes and remediation

### 1. LLM provider rate limiting (HTTP 429) (score 0.95)

Evidence:
- 10 of 22 recent requests failed with a rate-limit error
- error breakdown: {'RateLimitError': 10}

Remediation:
1. Raise the Azure OpenAI deployment TPM/RPM quota or add a second deployment/region behind the router.
2. Keep fallback-model routing enabled (SRE does this automatically) and raise the semantic-cache TTL.
3. Add client-side exponential backoff with jitter; cap concurrent LLM calls with a semaphore.

### 2. Query embedding / semantic-cache lookup dominates (score 0.64)

Evidence:
- stage 'cache_lookup' accounts for 47.9% of mean request time (mean 146.1 ms, p95 167.7 ms)
- overall P95 345.9 ms vs threshold 2500 ms

Remediation:
1. The stage embeds the query (bge on CPU is ~100+ ms): serve embeddings from an ONNX/quantised or GPU model, or a dedicated embedding endpoint.
2. Cap cache entries per tenant and move to a vector-indexed cache (Redis Stack / vector search).

## Slowest query plans

| total ms | hops | seeds | edges | retries |
|---|---|---|---|---|
| 506.47 | 2 | 3 | 8 | 0 |
| 345.85 | 2 | 3 | 15 | 0 |
| 333.57 | 2 | 3 | 13 | 0 |
| 310.75 | 2 | 3 | 16 | 0 |
| 302.37 | 2 | 3 | 15 | 0 |

## Recent incidents

- llm_rate_limit: 3 HTTP 429s in last 20 requests; routing to fallback model
- breaker_open: Circuit breaker opened: error rate 50% over last 20 requests

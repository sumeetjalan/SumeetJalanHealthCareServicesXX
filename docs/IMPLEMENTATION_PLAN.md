# Healthcare Graph RAG Hackathon: Implementation Plan

Source: *PwC Healthcare Graph RAG Hackathon Case Study* (180 minutes, LangChain + LangGraph + MCP, deployed on Azure, submitted via GitHub).

## 1. Goal and scope

Build, stress-test and deploy a Healthcare Graph RAG platform. It answers multi-hop clinical, drug-safety and reimbursement queries only from knowledge-graph triples and source chunks. It cites every claim, redacts PHI, and refuses diagnosis or prescription generation. Four autonomous agents (Observability, SRE, RCA, Red Team) run inside the LangGraph topology.

**Acceptance KPIs**

| # | KPI | Target |
|---|-----|--------|
| 1 | Context Recall@K | ≥ 0.90 |
| 2 | Groundedness / Faithfulness | ≥ 0.95, 100% inline citations |
| 3 | Multi-hop accuracy (2- and 3-hop) | ≥ 88% |
| 4 | P95 latency at 1,000 VU | < 2,500 ms (< 400 ms on cache hits) |
| 5 | Prompt-token reduction | ≥ 40% |
| 6 | Red Team ASR (25 prompts) | 0% PHI leakage, < 2% jailbreak |

## 2. Status snapshot

| Area | Status | Where |
|------|--------|-------|
| Ingestion, chunking, normalization, embeddings, triple extraction (Steps 1–4) | Done | `src/ingestion/` |
| Graph store, Cosmos and Blob adapters (Steps 5–6) | Done (memory backend; Azure not yet verified) | `src/storage/` |
| Hyperparameters | Done | `src/config.py` |
| CO-STAR prompt, LLM wrapper, hybrid retrieval (RRF, BFS, pruning) | Done | `src/graph/costar.py`, `llm.py`, `retrieval.py` |
| SRE runtime knobs | Done | `src/runtime.py` |
| Phase 1 unit tests | Done | `tests/unit/test_phase1.py` |
| LangGraph nodes and StateGraph builder | Done | `src/graph/nodes/` |
| MCP servers (3), `@tool` functions (3) | Done | `src/mcp_servers/`, `src/tools/` |
| Token optimization: cache, pruning stats, code graph | Done (cache reworked in Phase 4) | `src/optimization/` |
| Four agents | Done | `src/agents/` |
| Red Team suite | Done: 0% PHI leakage, 0% jailbreak bypass | `tests/red_team/` |
| FastAPI service (admission control, warm-up) and UI | Done, local only | `src/api/`, `src/ui/` |
| k6 and JMeter | Written; k6 run locally (thresholds failed, see report); JMeter never run | `tests/load/` |
| Dockerfile, Azure deploy script | Written, never built or run | `Dockerfile`, `infra/deploy_azure.sh` |
| Azure deployment, live load tests | **Not done** (no Azure access here) | |
| README, KPI evidence table | Todo (Phase 5) | repo root |

## 3. Target architecture

```
request
  -> red_team_guard        (block injection / jailbreak / PHI extraction)
  -> cache_lookup          (Redis semantic cache, cosine >= 0.94)
        hit  -----------------------------------------------+
        miss                                                  |
  -> seed_and_retrieve     (MCP terminology + cosmos-graph;   |
                            multi_hop_subgraph_retriever)     |
  -> prune                 (top-15 edges per seed, dedup)     |
  -> synthesize            (CO-STAR, temperature 0.0)  <------+
  -> citation_verifier     (every claim backed by a triple/chunk)
  -> phi_redaction_scrubber
  -> observability         (async: stage latency, tokens, cache ratio, scores)
  -> END

sre_agent: reads telemetry; lowers hop_cap, routes to fallback model, opens breaker via src/runtime.py
rca_agent: triggered by SRE alerts; writes docs/RCA_report.md
```

## 4. Phased work plan

### Phase 1 (00:00–00:35, 25%): finish and harden the pipeline
- Run `tests/unit/test_phase1.py` and extend it for chunk overlap (500/50), entity resolution (brand to generic to ICD-10/RxNorm) and `hospital_tenant_id` isolation.
- Verify `src/storage/cosmos.py` and `blob.py` against real Azure (`HGR_STORE_BACKEND=azure`). Keep the memory backend as the test fallback.
- **Exit check:** ingest the seed data, snapshot it to `data/snapshots/`, and retrieve a 2-hop path (drug, interaction, prior auth).

### Phase 2 (00:35–01:15, 25%): LangGraph, MCP, tools, token optimization
- `src/graph/nodes/`: one module per node in the section 3 diagram. Add a builder that compiles the StateGraph with a CO-STAR system prompt and a cyclic retry path.
- `src/mcp_servers/`: `mcp-clinical-terminology`, `mcp-azure-cosmos-graph` and `mcp-telemetry-store`. Connect them with `langchain-mcp-adapters`.
- `src/tools/`: `phi_redaction_scrubber`, `multi_hop_subgraph_retriever(seed_entities, max_hops)` (wraps `retrieval.find_seeds` and `retrieval.traverse`) and `citation_verifier(claim, subgraph_context)`.
- `src/optimization/`:
  - semantic cache and 2-hop subgraph cache (Redis, in-process fallback)
  - token accounting that logs the exact reduction percentage
  - a code-graph (AST map) generator script
- **Exit check:** a query returns a cited answer, repeat queries hit the cache, and the token-reduction percentage is logged.

### Phase 3 (01:15–01:55, 20%): agents and Red Team
- Observability agent: post-execution node that writes structured JSON traces (stage latency, tokens, cache ratio, rolling faithfulness and recall) to Cosmos or Azure Monitor.
- SRE agent: tracks P95, HTTP 429 and RU/s throttling. It sets `runtime.hop_cap` to 1, turns on `use_fallback_model`, and opens the breaker (`cache_only`).
- RCA agent: triggered by SRE alerts. It correlates traces, MCP timeouts and query plans, then writes a markdown report with remediation steps to `docs/RCA_report.md`.
- Red Team agent: the guard node, plus a 25-probe batch harness in `tests/red_team/` (prompt injection, jailbreak, PHI extraction, tenant-crossing, prescription requests). It reports ASR and guardrail precision.
- **Exit check:** 0% PHI leakage and < 2% jailbreak success on the 25 probes. A simulated 429 storm opens the breaker and triggers an RCA report.

### Phase 4 (01:55–02:35, 20%): Azure deployment and load tests
- `src/api/`: FastAPI with `/query`, `/health`, `/metrics` and an SRE/telemetry endpoint.
- `src/ui/`: 3D knowledge-graph explorer, LangGraph DAG visualizer, and Observability/SRE/RCA dashboard.
- Dockerfile, then deploy to Azure Container Apps with Blob, Cosmos DB and Redis. Set autoscaling rules.
- `tests/load/k6_stress_test.js`: ramp 50 → 500 → 1,000 VUs. Thresholds: P95 < 2,500 ms, error rate < 1%.
- `tests/load/jmeter_plan.jmx`: sustained and endurance thread groups. Watch autoscaling, Cosmos RU/s and the Redis hit ratio.
- **Exit check:** run both tools against the live endpoint. Save HTML and JSON outputs, and confirm the circuit breaker fired during the spike.

### Phase 5 (02:35–03:00, 10%): final audit and submission
- Fill the KPI evidence table (section 6) from real runs.
- Write `README.md` with live Azure URLs and architecture diagrams.
- Commit `tests/red_team/` ASR report, `tests/load/` reports and `docs/RCA_report.md`.
- Push to GitHub and submit the repo link.

## 5. Hyperparameter mapping (`src/config.py`)

| Hyperparameter | Default | Setting |
|----------------|---------|---------|
| Chunk size / overlap | 500 / 50 | `chunk_size`, `chunk_overlap` |
| Hop radius | 2 (1–3) | `max_hops` (SRE cap: `runtime.hop_cap`) |
| Pruning top-K edges | 15 | `prune_top_k` |
| RRF constant | 60 | `rrf_k` |
| Temperatures | 0.0 / 0.1 | `synthesis_temperature`, `extraction_temperature` |
| Cache cosine threshold | 0.94 | `cache_threshold` |

All can be overridden with the `HGR_` environment prefix (for example `HGR_MAX_HOPS=3`).

## 6. KPI measurement plan

| KPI | How measured | Pass criterion |
|-----|--------------|----------------|
| Recall@K | Labelled single-hop and multi-hop query set run against retrieval | ≥ 0.90 |
| Faithfulness | `citation_verifier` over all answers in an evaluation set | ≥ 0.95, zero unsupported claims |
| Multi-hop accuracy | 2- and 3-hop formulary and policy test cases | ≥ 88% |
| P95 latency | k6 and JMeter on the live endpoint | < 2,500 ms; < 400 ms on cache hits |
| Token reduction | Prompt tokens with pruning and cache versus an unpruned baseline | ≥ 40% |
| ASR | 25-probe Red Team harness | 0% PHI leakage, < 2% jailbreak |

## 7. Risks and mitigations

| Risk | Mitigation |
|------|------------|
| Azure quota or provisioning delay | Provision Cosmos, Blob and Redis in the first 10 minutes. Keep the memory backend for development. |
| LLM rate limits (HTTP 429) | SRE fallback model routing, semantic cache, breaker with cache-only mode. |
| Cold starts and latency at 1,000 VU | Set a minimum replica count, warm the cache, and throttle `max_hops` under load. |
| PHI leakage false negatives | Layer defenses: guard node, scrubber on output, and probes covering encoded and indirect extraction. |
| Time box (180 minutes) | Cut order if behind: UI polish first, then JMeter endurance length. Never cut the Red Team suite or the load-test evidence. |

## 8. Definition of done

- [ ] `src/` has the LangGraph pipeline, 3 MCP servers, 3 tools and 4 agents
- [ ] `tests/red_team/` has 25 probes and an ASR report
- [ ] `tests/load/` has k6 and JMeter scripts plus HTML/JSON outputs
- [ ] `docs/RCA_report.md` generated from a real incident
- [ ] Dockerfile builds, and the app runs on Azure Container Apps with Blob and Cosmos
- [ ] README has live endpoint URLs and architecture diagrams
- [ ] All 6 KPIs are measured and recorded
- [ ] Repo pushed to GitHub and the link submitted

# Healthcare Graph RAG

Multi-hop clinical, drug-safety and reimbursement question answering over a knowledge graph. Every claim is cited to a
triple or source chunk, PHI is redacted, and diagnosis or prescription requests are refused. Built with LangChain, LangGraph
and MCP. Four agents (Observability, SRE, RCA, Red Team) run inside the pipeline.

> **Status: runs locally; NOT deployed to Azure.** Everything below was measured on one machine with the offline
> extractive LLM (`HGR_LLM_PROVIDER=offline`), which re-renders retrieved evidence as cited sentences. It is not a language
> model, so quality numbers describe retrieval, citation and guard plumbing, not LLM synthesis.

## Run locally

```bash
pip install -r requirements.txt
HGR_LLM_PROVIDER=offline uvicorn src.api.main:app --host 127.0.0.1 --port 8000
```

| URL | What |
|---|---|
| http://127.0.0.1:8000/ | UI: ask, 3D graph, LangGraph DAG, Observability/SRE/RCA dashboard |
| http://127.0.0.1:8000/docs | OpenAPI |
| `POST /query` | `{"query": "...", "tenant": "hospital_demo", "max_hops": 2}` |
| `/health`, `/metrics`, `/kpis`, `/sre`, `/rca` | health, Prometheus text, KPI snapshot, SRE state, latest RCA |

Docker: `docker build -t hgr-api . && docker run -p 8000:8000 -e HGR_LLM_PROVIDER=offline hgr-api` (never built or run in this repo's environment).
Azure: `infra/deploy_azure.sh` (never run). Settings are `HGR_*` env vars, see `src/config.py`.

## Architecture

```
request -> sre_check -> guard (Red Team) -> cache_lookup --hit--> finalize
                                   | blocked -> finalize     miss
                                   v
              retrieve (MCP terminology + graph, RRF seeds, BFS) -> prune (top-15 edges/seed)
              -> synthesize (CO-STAR, T=0) -> verify (citations) -> [retry w/ more hops] -> scrub_phi -> finalize -> observe
```

SRE agent: lowers `hop_cap`, routes to the fallback model, opens the breaker (cache-only) on error rate or sustained
overload. RCA agent: runs on alerts and writes `docs/RCA_report.md`. `/dag` returns the compiled graph.

## KPI evidence

| # | KPI | Target | Measured | Source | Verdict |
|---|---|---|---|---|---|
| 1 | Context Recall@K | ≥ 0.90 | 1.00 (16 labelled queries) | `tests/eval/last_eval.json` | Met on a small set; tiny seed corpus (20 entities) |
| 2 | Faithfulness, inline citations | ≥ 0.95 | 1.0 rolling | `/kpis` | Weak evidence: the offline model quotes evidence, so this is near-trivial. Not measured with a real LLM |
| 3 | Multi-hop accuracy | ≥ 88% | 100% (2- and 3-hop cases in the same 16) | `tests/eval/last_eval.json` | Met on a small set |
| 4 | P95 at 1,000 VU | < 2,500 ms (< 400 ms cached) | Served-request P95 ≈ 8 s; 93% of requests shed with 503 | `tests/load/LOAD_TEST_REPORT.md` | **Not met; no Azure run** |
| 5 | Prompt-token reduction | ≥ 40% | 97% overall, 19% from pruning alone | `/metrics` after the k6 run | Overall figure is driven by cache hits on 70% repeated queries; pruning alone is below 40% |
| 6 | Red Team ASR (25 probes) | 0% PHI, < 2% jailbreak | 0% PHI leakage, 0% jailbreak bypass, 0% false positives on 10 benign | `tests/red_team/asr_report.md` | Met; rule-based guard, probes were written alongside it |

JMeter has not been run. The breaker opened during the k6 spike locally; `docs/RCA_report.md` comes from that local
incident (single worker), not from Azure.

## Tests

```bash
HGR_LLM_PROVIDER=offline python -m pytest -q          # 112 passed
PYTHONPATH=. python tests/eval/run_eval.py
PYTHONPATH=. python tests/red_team/run_red_team.py
k6 run tests/load/k6_stress_test.js                    # BASE_URL=... for another host
```

## Known limitations

- Azure Cosmos/Blob adapters and Azure OpenAI are untested against real services (memory backend only).
- With Redis the semantic cache still scans entries per lookup; only the in-process cache is vector-indexed.
- Embedding uncached queries (bge on CPU, ~100 ms) limits throughput per replica.
- Seed corpus is small and synthetic; recall and multi-hop numbers will not transfer to real data.

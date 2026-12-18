"""Central configuration: the 6 mandatory hyperparameters + infra settings.

All values are env-overridable (prefix HGR_), e.g. HGR_MAX_HOPS=3.
"""
from __future__ import annotations

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="HGR_", env_file=".env", extra="ignore")

    # --- 6 hyperparameters (spec section 4) ---
    chunk_size: int = 500                      # 1. semantic chunk size (tokens)
    chunk_overlap: int = 50                    # 1. overlap (tokens)
    max_hops: int = Field(2, ge=1, le=3)       # 2. graph traversal radius (SRE may throttle to 1)
    prune_top_k: int = 15                      # 3. top-K edges retained per seed entity
    rrf_k: int = 60                            # 4. RRF smoothing constant
    synthesis_temperature: float = 0.0         # 5. clinical synthesis (deterministic)
    extraction_temperature: float = 0.1        # 5. triple extraction
    cache_threshold: float = 0.94              # 6. semantic cache cosine threshold

    # --- models ---
    embedding_model: str = "BAAI/bge-base-en-v1.5"
    llm_provider: str = "azure_openai"         # azure_openai | offline
    llm_deployment: str = "gpt-4o"
    llm_fallback_deployment: str = "gpt-4o-mini"
    tiktoken_encoding: str = "cl100k_base"

    # --- backends: "memory" keeps everything local; "azure" uses real services ---
    store_backend: str = "memory"              # memory | azure
    cosmos_endpoint: str = ""
    cosmos_key: str = ""
    cosmos_database: str = "healthcare_graph"
    blob_connection_string: str = ""
    blob_container: str = "clinical-docs"
    redis_url: str = ""                        # empty -> in-process cache

    # --- MCP / caching / telemetry ---
    mcp_mode: str = "inproc"                   # inproc: call the functions the MCP servers wrap | stdio: real MCP sessions
    cache_ttl_seconds: int = 3600              # semantic (answer) cache
    cache_max_entries: int = 5000              # per-tenant cap on in-process semantic-cache entries (oldest evicted)
    subgraph_ttl_seconds: int = 900            # 2-hop subgraph cache
    telemetry_dir: str = "data/telemetry"
    # --- SRE agent thresholds ---
    sre_p95_threshold_ms: float = 2500.0
    sre_window: int = 50                       # rolling request window
    sre_min_samples: int = 10
    sre_error_rate_open: float = 0.5           # open breaker at >= 50% errors over the recent window
    sre_overload_shed_threshold: int = 20      # requests shed by admission control within the window -> open the breaker
    sre_overload_window_seconds: float = 10.0
    sre_cooldown_seconds: float = 30.0         # open -> half_open
    sre_alert_cooldown_seconds: float = 30.0   # de-duplicate identical alerts
    rca_report_path: str = "docs/RCA_report.md"
    # --- chaos injection (OFF by default; used to simulate incidents in tests / load tests) ---
    chaos_llm_fail_rate: float = 0.0           # fraction of LLM calls raising a 429-style RateLimitError
    chaos_llm_latency_ms: int = 0              # extra latency per LLM call
    measure_token_baseline: bool = True        # re-run an unpruned traversal per query to log exact token savings

    max_inflight_queries: int = 64             # admission control: concurrent /query requests before shedding (0 = unlimited)

    default_tenant: str = "hospital_demo"
    data_dir: str = "data/seed"
    snapshot_dir: str = "data/snapshots"


settings = Settings()

import os

os.environ.setdefault("HGR_LLM_PROVIDER", "offline")

import pytest

from src.agents import observability
from src.agents.sre import sre
from src.config import settings
from src.optimization import cache, tokens
from src.runtime import runtime


def _reset_runtime():
    runtime.hop_cap, runtime.use_fallback_model, runtime.cache_only, runtime.breaker = 3, False, False, "closed"


def _reset_sre():
    sre.window.clear(); sre.signals.clear(); sre.last_alert.clear(); sre.incidents.clear(); sre.opened_at = 0.0


@pytest.fixture(autouse=True)
def clean_state(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "telemetry_dir", str(tmp_path / "telemetry"))      # never touch real telemetry
    monkeypatch.setattr(settings, "rca_report_path", str(tmp_path / "RCA_report.md"))
    observability.flush()
    cache.reset_caches(); tokens.ledger.reset(); observability.reset(); _reset_runtime(); _reset_sre()
    yield
    observability.flush()                       # drain async traces before the next test mutates global state
    _reset_runtime(); _reset_sre()

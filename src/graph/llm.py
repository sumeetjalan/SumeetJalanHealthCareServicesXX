"""LLM factory. `azure_openai` for production; `offline` is a deterministic extractive stand-in
so the full pipeline (and tests) run without credentials.

The offline model is NOT a language model: it re-renders the EVIDENCE block of the prompt as cited
sentences. Any KPI measured with it reflects retrieval/citation plumbing, not LLM synthesis quality.
"""
from __future__ import annotations

import re
from types import SimpleNamespace

from src.config import settings
from src.runtime import runtime


class OfflineLLM:
    name = "offline-extractive"

    def invoke(self, prompt) -> SimpleNamespace:
        text = prompt if isinstance(prompt, str) else "\n".join(getattr(m, "content", str(m)) for m in prompt)
        q = (re.search(r"QUESTION:\s*(.*)", text) or [None, ""])[1].lower()
        ev = text.split("EVIDENCE:")[-1] if "EVIDENCE:" in text else ""
        lines = [l.strip() for l in ev.splitlines() if l.strip().startswith("- [Source:")]
        if not lines:
            return SimpleNamespace(content="Insufficient evidence in the knowledge graph to answer this query.")
        words = {w for w in re.findall(r"[a-z0-9]{4,}", q)}
        scored = sorted(lines, key=lambda l: -len(words & set(re.findall(r"[a-z0-9]{4,}", l.lower()))))
        out = [l[2:] for l in scored[:6]]  # drop "- "
        return SimpleNamespace(content="\n".join(f"- {re.sub(r'^(\[Source: [^\]]+\])\s*(.*)$', r'\2 \1', l)}" for l in out))

    def with_structured_output(self, schema):
        raise NotImplementedError("structured output requires a real LLM provider")


class RateLimitError(Exception):
    """Simulated HTTP 429 from the LLM provider (chaos injection only)."""


class ChaosLLM:
    """Wraps any LLM with configurable failure/latency injection so SRE/RCA can be exercised deterministically."""

    def __init__(self, inner):
        self.inner, self.name = inner, getattr(inner, "name", type(inner).__name__)

    def invoke(self, prompt):
        import random
        import time
        if settings.chaos_llm_latency_ms:
            time.sleep(settings.chaos_llm_latency_ms / 1000)
        if random.random() < settings.chaos_llm_fail_rate:
            raise RateLimitError("429 Too Many Requests (chaos injection)")
        return self.inner.invoke(prompt)


def get_llm(temperature: float | None = None, fallback: bool | None = None):
    """fallback=None -> follow SRE runtime routing state."""
    llm = _get_llm(temperature, fallback)
    return ChaosLLM(llm) if (settings.chaos_llm_fail_rate or settings.chaos_llm_latency_ms) else llm


def _get_llm(temperature, fallback):
    if settings.llm_provider == "offline":
        return OfflineLLM()
    use_fallback = runtime.use_fallback_model if fallback is None else fallback
    from langchain_openai import AzureChatOpenAI
    return AzureChatOpenAI(
        azure_deployment=settings.llm_fallback_deployment if use_fallback else settings.llm_deployment,
        temperature=settings.synthesis_temperature if temperature is None else temperature,
        timeout=30, max_retries=1)

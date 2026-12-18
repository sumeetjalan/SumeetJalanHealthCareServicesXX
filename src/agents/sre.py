"""SRE agent: rolling health check + circuit breaker. Mutates `runtime` (hop_cap, use_fallback_model, cache_only).

Signals: P95 latency, LLM rate limits (HTTP 429 / RateLimit errors), Cosmos RU/s throttling (429s from Cosmos),
error rate.  Actions (all reversible): hop_cap 3->1, route to the fallback model, open the breaker (cache-only mode).
Breaker: closed -> open (error rate) -> half_open (after cooldown) -> closed (probe succeeds) | open (probe fails).
Alerts are written to the telemetry incident log and handed to the RCA agent (event-driven).
"""
from __future__ import annotations

import threading
import time
import uuid
from collections import deque
from typing import Callable

from src import telemetry
from src.config import settings
from src.runtime import RuntimeState, runtime

RATE_LIMIT_MARKERS = ("ratelimit", "429", "throttl", "toomanyrequests")


def is_rate_limit(error: str) -> bool:
    return any(m in (error or "").lower() for m in RATE_LIMIT_MARKERS)


class SREAgent:
    def __init__(self, rt: RuntimeState = runtime, clock: Callable[[], float] = time.monotonic,
                 on_alert: Callable[[dict], None] | None = None):
        self.rt, self.clock, self.on_alert = rt, clock, on_alert
        self.window: deque[dict] = deque(maxlen=settings.sre_window)
        self.signals: deque[tuple[float, str]] = deque(maxlen=500)
        self.opened_at = 0.0
        self.last_alert: dict[str, float] = {}
        self.incidents: list[dict] = []
        self._lock = threading.RLock()

    # ---- inputs ----
    def record(self, trace: dict) -> None:
        """Feed one completed request. Blocked (guard) requests are not service-health signals."""
        if trace.get("blocked"):
            return
        err = trace.get("error", "") or ""
        with self._lock:
            self.window.append({"latency_ms": trace.get("total_ms", 0.0), "error": err, "rate_limited": is_rate_limit(err),
                                "cache_hit": bool(trace.get("cache_hit"))})
            probe = not trace.get("cache_hit") and not trace.get("degraded") and trace.get("llm") not in ("", "none", None)
            if self.rt.breaker == "half_open" and probe:  # only a request that really exercised the LLM can decide
                (self._open("half-open probe failed", {}) if err else self._close("half-open probe succeeded"))

    def record_signal(self, kind: str) -> None:
        """Out-of-band infrastructure signals, e.g. 'cosmos_throttle' (HTTP 429 from Cosmos DB)."""
        with self._lock:
            self.signals.append((self.clock(), kind))
        self.evaluate()

    # ---- derived metrics ----
    def p95(self, cache_hits: bool | None = None) -> float:
        with self._lock:
            xs = sorted(w["latency_ms"] for w in self.window if cache_hits is None or w["cache_hit"] == cache_hits)
        return xs[min(len(xs) - 1, int(0.95 * len(xs)))] if xs else 0.0

    def _recent(self, n: int = 20) -> list[dict]:
        return list(self.window)[-n:]

    def error_rate(self) -> float:
        r = self._recent()
        return sum(1 for w in r if w["error"]) / len(r) if r else 0.0

    def rate_limit_count(self) -> int:
        return sum(1 for w in self._recent() if w["rate_limited"])

    def snapshot(self) -> dict:
        with self._lock:
            return {"breaker": self.rt.breaker, "hop_cap": self.rt.hop_cap, "fallback_model": self.rt.use_fallback_model,
                    "cache_only": self.rt.cache_only, "p95_ms": round(self.p95(), 1), "p95_cache_hit_ms": round(self.p95(True), 1),
                    "error_rate": round(self.error_rate(), 3), "rate_limits_recent": self.rate_limit_count(),
                    "samples": len(self.window)}

    # ---- decision loop ----
    def evaluate(self) -> list[str]:
        """Apply mitigations from current signals. Safe to call before every request. Returns actions taken."""
        actions: list[str] = []
        with self._lock:
            now = self.clock()
            if self.rt.breaker == "open" and now - self.opened_at >= settings.sre_cooldown_seconds:
                self.rt.breaker, self.rt.cache_only = "half_open", False
                self.window.clear()                        # judge the probe on fresh data, not the incident
                actions.append("breaker_half_open")
            n = len(self.window)
            enough = n >= settings.sre_min_samples
            p95, errs = self.p95(), self.error_rate()
            cosmos = sum(1 for t, k in self.signals if k == "cosmos_throttle" and now - t <= 30)

            shed = sum(1 for t, k in self.signals if k == "overload_shed" and now - t <= settings.sre_overload_window_seconds)
            if self.rt.breaker == "closed" and shed >= settings.sre_overload_shed_threshold:
                actions.append(self._open(f"sustained overload: {shed} requests shed by admission control in "
                                          f"{settings.sre_overload_window_seconds:.0f}s (queueing, not service time, is the bottleneck)", locals()))
            if self.rt.breaker == "closed" and enough and errs >= settings.sre_error_rate_open:
                actions.append(self._open(f"error rate {errs:.0%} over last {len(self._recent())} requests", locals()))
            if enough and self.rate_limit_count() >= 3 and not self.rt.use_fallback_model:
                self.rt.use_fallback_model = True
                actions.append("fallback_model")
                self._alert("llm_rate_limit", "high", f"{self.rate_limit_count()} HTTP 429s in last 20 requests; "
                            "routing to fallback model", ["use_fallback_model=True"])
            if (enough and p95 > settings.sre_p95_threshold_ms) or cosmos >= 3:
                if self.rt.hop_cap != 1:
                    self.rt.hop_cap = 1
                    actions.append("hop_cap=1")
                kind = "cosmos_throttle" if cosmos >= 3 else "p95_breach"
                detail = (f"{cosmos} Cosmos 429s in 30s" if cosmos >= 3
                          else f"P95 {p95:.0f} ms > {settings.sre_p95_threshold_ms:.0f} ms")
                self._alert(kind, "high", detail, ["hop_cap=1"])
            elif (self.rt.breaker == "closed" and enough and p95 < 0.6 * settings.sre_p95_threshold_ms
                  and self.rate_limit_count() == 0 and errs == 0 and cosmos == 0
                  and (self.rt.hop_cap != 3 or self.rt.use_fallback_model)):
                self.rt.hop_cap, self.rt.use_fallback_model = 3, False
                actions.append("recovered")
                self._alert("recovered", "info", f"P95 back to {p95:.0f} ms, no errors; restoring hop_cap=3 and primary model",
                            ["hop_cap=3", "use_fallback_model=False"], notify=False)
        return actions

    # ---- breaker ----
    def _open(self, why: str, ctx) -> str:
        self.rt.breaker, self.rt.cache_only, self.opened_at = "open", True, self.clock()
        self._alert("breaker_open", "critical", f"Circuit breaker opened: {why}", ["breaker=open", "cache_only=True"])
        return "breaker_open"

    def _close(self, why: str) -> None:
        self.rt.breaker, self.rt.cache_only = "closed", False
        self._alert("breaker_closed", "info", why, ["breaker=closed"], notify=False)

    def _alert(self, kind: str, severity: str, detail: str, actions: list[str], notify: bool = True) -> None:
        now = self.clock()
        if now - self.last_alert.get(kind, -1e9) < settings.sre_alert_cooldown_seconds and kind != "breaker_open":
            return
        self.last_alert[kind] = now
        inc = telemetry.append("incidents", {"id": uuid.uuid4().hex[:8], "type": kind, "severity": severity, "detail": detail,
                                             "actions": actions, "p95_ms": round(self.p95(), 1),
                                             "error_rate": round(self.error_rate(), 3),
                                             "snapshot": {"hop_cap": self.rt.hop_cap, "breaker": self.rt.breaker,
                                                          "fallback": self.rt.use_fallback_model}})
        self.incidents.append(inc)
        if notify and self.on_alert:
            self.on_alert(inc)


sre = SREAgent()

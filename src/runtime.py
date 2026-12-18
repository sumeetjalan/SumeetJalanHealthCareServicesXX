"""Process-wide runtime knobs mutated by the SRE agent (Phase 3) and read by graph nodes."""
from __future__ import annotations

import threading
from dataclasses import dataclass, field


@dataclass
class RuntimeState:
    hop_cap: int = 3                    # SRE lowers to 1 under load
    use_fallback_model: bool = False    # SRE routes to the cheaper model on 429s
    cache_only: bool = False            # circuit open: serve cache or degraded answer, no LLM
    breaker: str = "closed"             # closed | open | half_open
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def effective_hops(self, requested: int) -> int:
        return max(1, min(requested, self.hop_cap))


runtime = RuntimeState()

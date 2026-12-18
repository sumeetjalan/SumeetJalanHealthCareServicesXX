"""Simulate an LLM 429 storm (chaos injection) so SRE mitigations + the RCA report can be demonstrated.

    HGR_LLM_PROVIDER=offline python3 scripts/simulate_incident.py

Writes docs/RCA_report.md (with a SIMULATED banner) and prints the incident log. Telemetry goes to a temp dir.
"""
import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
os.environ.setdefault("HGR_LLM_PROVIDER", "offline")

from src import telemetry
from src.agents import observability
from src.config import settings
from src.graph import builder
from src.ingestion import pipeline
from src.runtime import runtime

settings.telemetry_dir = tempfile.mkdtemp(prefix="telemetry_")
settings.rca_report_path = os.path.join(tempfile.mkdtemp(prefix="rca_"), "RCA_report.md")   # never edit docs/ until we know RCA ran
pipeline.build(settings.default_tenant, settings.data_dir, verbose=False)
queries = ["Does rivaroxaban need prior authorization for stage 4 CKD?", "Which enzyme metabolizes warfarin?",
           "Why does fluconazole raise bleeding risk with warfarin?", "What does atorvastatin treat?"]
for q in queries * 3:                                    # healthy baseline traffic
    builder.run_query(q + " ", settings.default_tenant)
observability.flush()
settings.chaos_llm_fail_rate = 1.0                      # provider starts returning 429 for every call
drugs = ["warfarin", "rivaroxaban", "atorvastatin", "metformin", "fluconazole", "amiodarone", "clarithromycin", "simvastatin"]
topics = ["ICD-10 codes linked to {d}", "billing codes for monitoring {d}", "contraindications of {d}", "policies governing {d}"]
# distinct questions on purpose: near-duplicates would be absorbed by the semantic cache and never reach the failing LLM
for i in range(16):
    builder.run_query(topics[i % 4].format(d=drugs[i % 8]) + "?", settings.default_tenant)
    observability.flush()
print("runtime:", {"breaker": runtime.breaker, "hop_cap": runtime.hop_cap, "fallback": runtime.use_fallback_model})
for inc in telemetry.read("incidents", 20):
    print(f"  incident {inc['type']:14} {inc['severity']:8} {inc['detail']}")
p = Path(settings.rca_report_path)
if not p.exists() or runtime.breaker != "open":
    sys.exit("simulation did not produce the expected incident (breaker not open / no RCA report); docs/ left untouched")
banner = ("> **SIMULATED INCIDENT.** Produced by `scripts/simulate_incident.py` using chaos injection "
          "(`HGR_CHAOS_LLM_FAIL_RATE=1.0`) against the offline LLM. It demonstrates the SRE -> RCA pipeline; "
          "replace with a report from a real incident (Phase 4 load test).\n\n")
out = Path("docs/RCA_report.md")
out.parent.mkdir(exist_ok=True)
out.write_text(banner + p.read_text(encoding="utf-8"), encoding="utf-8")
print("wrote", out)

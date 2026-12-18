"""Retrieval evaluation: Context Recall@K and multi-hop accuracy on a labelled query set.

    HGR_LLM_PROVIDER=offline python3 -m tests.eval.run_eval

Context recall = fraction of gold edges present in the retrieved subgraph (averaged over queries).
Multi-hop accuracy = fraction of multi-hop queries (2- and 3-hop) whose gold edges are ALL retrieved.
This measures retrieval only; it says nothing about LLM synthesis quality.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

os.environ.setdefault("HGR_LLM_PROVIDER", "offline")   # reproducible, never calls a live LLM

from src.config import settings
from src.graph import retrieval
from src.ingestion import pipeline

QUERIES = Path(__file__).with_name("queries.json")
EVAL_TENANT = "eval_tenant"


def evaluate(tenant: str = EVAL_TENANT, n_seeds: int = 3, build: bool = True) -> dict:
    if build:
        pipeline.build(tenant, settings.data_dir, verbose=False)
    rows = []
    for q in json.loads(QUERIES.read_text()):
        seeds = [s for s, _ in retrieval.find_seeds(tenant, q["query"], n=n_seeds)]
        res = retrieval.traverse(tenant, seeds, max_hops=q["hops"])
        got = {(e["source"], e["relation"], e["target"]) for e in res["edges"]}
        gold = {tuple(g) for g in q["gold_edges"]}
        rows.append({"id": q["id"], "kind": q["kind"], "hops": q["hops"], "seeds": seeds,
                     "recall": len(gold & got) / len(gold) if gold else 1.0, "missing": sorted(gold - got)})
    multi = [r for r in rows if r["kind"] == "multi"]
    return {
        "context_recall": sum(r["recall"] for r in rows) / len(rows),
        "single_hop_recall": sum(r["recall"] for r in rows if r["kind"] == "single") / max(1, len(rows) - len(multi)),
        "multi_hop_accuracy": sum(1 for r in multi if r["recall"] == 1.0) / max(1, len(multi)),
        "queries": len(rows), "rows": rows,
    }


def main() -> int:
    r = evaluate()
    Path(__file__).with_name("last_eval.json").write_text(json.dumps(
        {k: r[k] for k in ("context_recall", "single_hop_recall", "multi_hop_accuracy", "queries")}, indent=1))
    for row in r["rows"]:
        flag = "ok " if row["recall"] == 1.0 else "MISS"
        print(f"[{flag}] {row['id']:3} hops={row['hops']} recall={row['recall']:.2f} missing={row['missing']}")
    print(f"\nContext Recall@K     : {r['context_recall']:.3f}  (target >= 0.90)")
    print(f"Single-hop recall    : {r['single_hop_recall']:.3f}")
    print(f"Multi-hop accuracy   : {r['multi_hop_accuracy']:.3f}  (target >= 0.88)")
    return 0 if r["context_recall"] >= 0.90 and r["multi_hop_accuracy"] >= 0.88 else 1


if __name__ == "__main__":
    sys.exit(main())

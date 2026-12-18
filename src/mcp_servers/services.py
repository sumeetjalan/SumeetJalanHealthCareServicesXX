"""Plain-Python service layer. The MCP servers expose exactly these functions; in `inproc` mode the
graph calls them directly (no subprocess), in `stdio` mode it calls them through real MCP sessions."""
from __future__ import annotations

from src import telemetry
from src.graph import retrieval
from src.ingestion.normalize import get_terminology
from src.storage.graph_store import get_store


# --- mcp-clinical-terminology ---
def resolve_entities(text: str) -> list[dict]:
    """Canonical entities (brand/generic/RxNorm/ICD-10 normalised) mentioned in free text."""
    t = get_terminology()
    return [{"id": i, "name": t.lookup(i)["name"], "type": t.lookup(i)["type"]} for i in t.find_in_text(text)]


def lookup_code(code_or_name: str) -> dict:
    t = get_terminology()
    eid = t.resolve(code_or_name)
    if not eid:
        return {"found": False, "query": code_or_name}
    m = t.lookup(eid)
    return {"found": True, "id": eid, "name": m["name"], "type": m["type"],
            "aliases": m.get("aliases", []), "codes": m.get("codes", [])}


# --- mcp-azure-cosmos-graph ---
def get_neighbors(tenant: str, entity_id: str) -> list[dict]:
    return [{k: e[k] for k in ("source", "relation", "target", "weight", "direction")}
            for e in get_store().neighbors(tenant, entity_id)]


def subgraph(tenant: str, seeds: list[str], max_hops: int, top_k: int) -> dict:
    """Typed multi-hop traversal (1-3 hops) with per-seed top-K pruning; tenant-partitioned."""
    return retrieval.traverse(tenant, seeds, max_hops=max_hops, top_k=top_k)


# --- mcp-telemetry-store ---
def query_metrics(limit: int = 50) -> list[dict]:
    return telemetry.read("traces", limit)


def query_incidents(limit: int = 20) -> list[dict]:
    return telemetry.read("incidents", limit)

"""Single entry point the graph uses to reach MCP capabilities.

mode `inproc` (default): call the service functions the servers wrap - zero process overhead, used by
tests and load tests.  mode `stdio`: launch each server as a real MCP stdio subprocess and call tools
through `langchain-mcp-adapters` (one short-lived session per call; slower, proves the protocol path).
"""
from __future__ import annotations

import asyncio
import json
import sys
import threading

from src.config import settings
from src.mcp_servers import services

SERVERS = {
    "clinical-terminology": ("src.mcp_servers.clinical_terminology", {"resolve_entities", "lookup_code"}),
    "azure-cosmos-graph": ("src.mcp_servers.cosmos_graph", {"get_neighbors", "subgraph"}),
    "telemetry-store": ("src.mcp_servers.telemetry_store", {"query_metrics", "query_incidents"}),
}
LIST_TOOLS = {"resolve_entities", "get_neighbors", "query_metrics", "query_incidents"}
_loop: asyncio.AbstractEventLoop | None = None
_loop_lock = threading.Lock()


def _connections() -> dict:
    return {f"mcp-{name}": {"command": sys.executable, "args": ["-m", mod], "transport": "stdio"}
            for name, (mod, _) in SERVERS.items()}


def _run(coro):
    """Run a coroutine on a private background loop so sync LangGraph nodes and FastAPI threads can call it."""
    global _loop
    with _loop_lock:
        if _loop is None:
            _loop = asyncio.new_event_loop()
            threading.Thread(target=_loop.run_forever, daemon=True, name="mcp-loop").start()
    fut = asyncio.run_coroutine_threadsafe(coro, _loop)
    try:
        return fut.result(timeout=60)
    except TimeoutError:
        fut.cancel()                              # do not leave a hung call running on the loop
        raise


async def _call_stdio(server: str, tool: str, args: dict):
    from langchain_mcp_adapters.client import MultiServerMCPClient
    client = MultiServerMCPClient(_connections())
    tools = {t.name: t for t in await client.get_tools(server_name=f"mcp-{server}")}
    out = await tools[tool].ainvoke(args)
    return _decode(out)


def _decode(out):
    """MCP results arrive as content blocks / JSON strings; normalise back to Python data."""
    if isinstance(out, list) and out and isinstance(out[0], dict) and "text" in out[0]:
        out = out[0]["text"] if len(out) == 1 else [b["text"] for b in out]
    if isinstance(out, str):
        try:
            return json.loads(out)
        except json.JSONDecodeError:
            return out
    if isinstance(out, list):
        return [json.loads(x) if isinstance(x, str) else x for x in out]
    return out


def call(server: str, tool: str, args: dict, mode: str | None = None):
    mode = mode or settings.mcp_mode
    if server not in SERVERS or tool not in SERVERS[server][1]:
        raise KeyError(f"unknown MCP tool {server}.{tool}")
    if mode == "stdio":
        out = _run(_call_stdio(server, tool, args))
        if tool in LIST_TOOLS:                    # FastMCP emits one block per item: 0 -> empty, 1 -> bare object
            out = [] if out in (None, "", []) else (out if isinstance(out, list) else [out])
        return out
    return getattr(services, tool)(**args)

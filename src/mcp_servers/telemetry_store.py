"""mcp-telemetry-store: incident and metric querying.  Run: python -m src.mcp_servers.telemetry_store"""
from mcp.server.fastmcp import FastMCP

from src.mcp_servers import services

mcp = FastMCP("mcp-telemetry-store")


@mcp.tool()
def query_metrics(limit: int = 50) -> list[dict]:
    """Most recent per-query traces (stage latency, tokens, cache hit, scores)."""
    return services.query_metrics(limit)


@mcp.tool()
def query_incidents(limit: int = 20) -> list[dict]:
    """Most recent SRE incidents / alerts."""
    return services.query_incidents(limit)


if __name__ == "__main__":
    mcp.run()

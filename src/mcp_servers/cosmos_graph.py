"""mcp-azure-cosmos-graph: tenant-partitioned subgraph traversal over the graph store.

NOTE: the store is Cosmos DB NoSQL (adjacency documents), not a Cosmos Gremlin account, so the query
surface is a typed traversal API rather than literal Cypher/Gremlin text.
Run: python -m src.mcp_servers.cosmos_graph"""
from mcp.server.fastmcp import FastMCP

from src.mcp_servers import services

mcp = FastMCP("mcp-azure-cosmos-graph")


@mcp.tool()
def get_neighbors(tenant: str, entity_id: str) -> list[dict]:
    """Typed edges incident to an entity."""
    return services.get_neighbors(tenant, entity_id)


@mcp.tool()
def subgraph(tenant: str, seeds: list[str], max_hops: int = 2, top_k: int = 15) -> dict:
    """1-3 hop traversal from seed entities, pruned to the top-K highest-weight triples per seed."""
    return services.subgraph(tenant, seeds, max_hops, top_k)


if __name__ == "__main__":
    mcp.run()

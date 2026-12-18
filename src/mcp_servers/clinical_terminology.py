"""mcp-clinical-terminology: ICD-10 / RxNorm code lookup.  Run: python -m src.mcp_servers.clinical_terminology"""
from mcp.server.fastmcp import FastMCP

from src.mcp_servers import services

mcp = FastMCP("mcp-clinical-terminology")


@mcp.tool()
def resolve_entities(text: str) -> list[dict]:
    """Find canonical drug / condition / policy entities mentioned in text."""
    return services.resolve_entities(text)


@mcp.tool()
def lookup_code(code_or_name: str) -> dict:
    """Resolve an ICD-10 code, RxNorm id, brand or generic name to its canonical node."""
    return services.lookup_code(code_or_name)


if __name__ == "__main__":
    mcp.run()

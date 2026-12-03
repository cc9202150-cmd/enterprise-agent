"""MCP server exposing the enterprise systems as tools.

Any MCP client can use it (this repo's agent, Claude Desktop, Claude Code, ...):

    python -m enterprise_agent.mcp_server          # stdio transport

Tools
  get_database_schema       MES schema + "today" (read-only)
  run_sql                   read-only SELECT against the MES database
  search_documents          BM25 search over SOPs / handbooks
  get_inventory             ERP inventory (REST GET)
  list_maintenance_tickets  ERP tickets (REST GET)
  create_maintenance_ticket ERP tickets (REST POST)  <- the only tool with a side effect
"""

from __future__ import annotations

import json
import logging

import httpx
from mcp.types import ToolAnnotations

try:  # mcp >= 2.0
    from mcp.server.mcpserver import MCPServer
except ImportError:  # mcp 1.x
    from mcp.server.fastmcp import FastMCP as MCPServer

from .config import Settings
from .datagen import ensure_data
from .knowledge import DocumentIndex, load_chunks
from .sql_tools import SQLRejected, describe_schema, run_query

logging.getLogger("httpx").setLevel(logging.WARNING)  # keep stderr quiet; stdout carries MCP messages
settings = Settings.from_env()
ensure_data(settings.data_dir)
_index = DocumentIndex(load_chunks())

mcp = MCPServer("enterprise-data")

READ_ONLY = ToolAnnotations(readOnlyHint=True, destructiveHint=False, openWorldHint=False)
WRITES = ToolAnnotations(readOnlyHint=False, destructiveHint=False, idempotentHint=False, openWorldHint=False)


def _erp_client() -> httpx.AsyncClient:
    if settings.erp_api_url:
        return httpx.AsyncClient(base_url=settings.erp_api_url, timeout=15)
    from .erp_api import app  # in-process: same HTTP semantics, no separate server to run

    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://erp", timeout=15)


async def _erp(method: str, path: str, **kwargs) -> str:
    async with _erp_client() as client:
        resp = await client.request(method, path, **kwargs)
    if resp.status_code >= 400:
        return json.dumps({"error": resp.status_code, "detail": resp.json().get("detail")}, ensure_ascii=False)
    return json.dumps(resp.json(), ensure_ascii=False)


@mcp.tool(annotations=READ_ONLY)
def get_database_schema() -> str:
    """Return the MES (manufacturing execution system) database schema: production lines, products,
    daily yield and defect records. Call this before writing SQL. Also states the data's 'today' date."""
    return describe_schema(settings.factory_db)


@mcp.tool(annotations=READ_ONLY)
def run_sql(query: str) -> str:
    """Run ONE read-only SQLite SELECT query on the MES database and return columns and rows as JSON.
    Use for yields, defect counts, output quantities and line information. Writes are rejected.
    Max 200 rows - aggregate with GROUP BY instead of fetching raw rows."""
    try:
        return json.dumps(run_query(settings.factory_db, query), ensure_ascii=False)
    except SQLRejected as exc:
        return json.dumps({"error": "rejected", "detail": str(exc)})
    except Exception as exc:  # SQL syntax errors etc. go back to the model so it can fix the query
        return json.dumps({"error": "sql_error", "detail": str(exc)})


@mcp.tool(annotations=READ_ONLY)
def search_documents(query: str, top_k: int = 3) -> str:
    """Search internal SOPs and handbooks (defect handling, reflow profile, stencil cleaning,
    maintenance ticket policy, inventory/reorder policy, maintenance schedule).
    Returns the best matching sections with their document id. Query in Chinese or English keywords."""
    hits = _index.search(query, top_k=max(1, min(top_k, 5)))
    return json.dumps([{"doc_id": c.doc_id, "document": c.doc_title, "section": c.section, "score": s,
                        "text": c.text} for c, s in hits], ensure_ascii=False)


@mcp.tool(annotations=READ_ONLY)
async def get_inventory(part_no: str | None = None, below_safety_stock: bool = False) -> str:
    """Look up ERP inventory. Give part_no for one part (on_hand, safety_stock, lead_time_days),
    or below_safety_stock=true to list every part whose stock is below its safety stock."""
    if part_no:
        return await _erp("GET", f"/inventory/{part_no}")
    return await _erp("GET", "/inventory", params={"below_safety_stock": str(below_safety_stock).lower()})


@mcp.tool(annotations=READ_ONLY)
async def list_maintenance_tickets(line_id: str | None = None, status: str | None = None) -> str:
    """List maintenance tickets in the ERP, optionally filtered by line_id (e.g. L3) and status (open/closed).
    Check this before creating a ticket to avoid duplicates."""
    params = {k: v for k, v in {"line_id": line_id, "status": status}.items() if v}
    return await _erp("GET", "/tickets", params=params)


@mcp.tool(annotations=WRITES)
async def create_maintenance_ticket(line_id: str, title: str, description: str, priority: str) -> str:
    """Create a maintenance ticket in the ERP. priority must be P1, P2 or P3 (see the ticket policy
    document for the rules). Only call this when the user asks for a ticket to be opened.
    description should include the period, yield figures, main defect code and actions taken."""
    return await _erp("POST", "/tickets", json={"line_id": line_id, "title": title,
                                                "description": description, "priority": priority})


def main() -> None:
    mcp.run()


if __name__ == "__main__":
    main()

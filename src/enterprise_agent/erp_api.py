"""Mock ERP / maintenance REST API (FastAPI).

Stands in for an internal enterprise system the agent must integrate with over HTTP.

    uvicorn enterprise_agent.erp_api:app --port 8001
"""

from __future__ import annotations

import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Literal

from fastapi import Depends, FastAPI, HTTPException
from pydantic import BaseModel, Field

from .config import Settings
from .datagen import LINES, ensure_data

VALID_LINES = {line[0] for line in LINES}


class TicketIn(BaseModel):
    line_id: str = Field(description="Production line id, e.g. L3")
    title: str = Field(min_length=3, max_length=120)
    description: str = Field(min_length=10, max_length=4000)
    priority: Literal["P1", "P2", "P3"]


def get_db_path() -> Path:
    settings = Settings.from_env()
    ensure_data(settings.data_dir)
    return settings.erp_db


@contextmanager
def _db(path: Path) -> Iterator[sqlite3.Connection]:
    """Commit on success and ALWAYS close (sqlite3's own context manager only commits)."""
    con = sqlite3.connect(path)
    try:
        with con:
            yield con
    finally:
        con.close()


def _rows(con: sqlite3.Connection, sql: str, args: tuple = ()) -> list[dict]:
    cur = con.execute(sql, args)
    cols = [d[0] for d in cur.description]
    return [dict(zip(cols, r, strict=True)) for r in cur.fetchall()]


def create_app() -> FastAPI:
    app = FastAPI(title="Mock ERP / Maintenance API", version="0.1.0")

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok"}

    @app.get("/inventory")
    def list_inventory(below_safety_stock: bool = False, db: Path = Depends(get_db_path)) -> list[dict]:
        sql = "SELECT * FROM parts"
        if below_safety_stock:
            sql += " WHERE on_hand < safety_stock"
        with _db(db) as con:
            return _rows(con, sql + " ORDER BY part_no")

    @app.get("/inventory/{part_no}")
    def get_part(part_no: str, db: Path = Depends(get_db_path)) -> dict:
        with _db(db) as con:
            rows = _rows(con, "SELECT * FROM parts WHERE part_no = ?", (part_no.upper(),))
        if not rows:
            raise HTTPException(404, f"part {part_no} not found")
        return rows[0]

    @app.get("/tickets")
    def list_tickets(line_id: str | None = None, status: str | None = None,
                     db: Path = Depends(get_db_path)) -> list[dict]:
        sql, args = "SELECT * FROM maintenance_tickets WHERE 1=1", []
        if line_id:
            sql += " AND line_id = ?"
            args.append(line_id.upper())
        if status:
            sql += " AND status = ?"
            args.append(status)
        with _db(db) as con:
            return _rows(con, sql + " ORDER BY ticket_id", tuple(args))

    @app.post("/tickets", status_code=201)
    def create_ticket(ticket: TicketIn, db: Path = Depends(get_db_path)) -> dict:
        line = ticket.line_id.upper()
        if line not in VALID_LINES:
            raise HTTPException(422, f"unknown line_id {ticket.line_id}; valid: {sorted(VALID_LINES)}")
        with _db(db) as con:
            dup = _rows(con, "SELECT ticket_id FROM maintenance_tickets WHERE line_id=? AND status='open' "
                             "AND title=?", (line, ticket.title))
            if dup:
                raise HTTPException(409, f"open ticket {dup[0]['ticket_id']} already exists for this issue")
            cur = con.execute(
                "INSERT INTO maintenance_tickets (line_id, title, description, priority, created_at) "
                "VALUES (?,?,?,?,?)",
                (line, ticket.title, ticket.description, ticket.priority, datetime.now().isoformat(timespec="seconds")),
            )
            return _rows(con, "SELECT * FROM maintenance_tickets WHERE ticket_id=?", (cur.lastrowid,))[0]

    return app


app = create_app()

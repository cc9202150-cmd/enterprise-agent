"""Read-only SQL access to the MES database, with layered guards.

An LLM writes the SQL, so the query is treated as untrusted input:
  1. the database is opened read-only (SQLite URI mode=ro);
  2. an authorizer callback rejects anything other than reads and pure functions;
  3. only a single SELECT / WITH statement is accepted;
  4. results are capped (rows and execution steps) so a runaway query cannot hang the agent.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

MAX_ROWS = 200
MAX_VM_STEPS = 5_000_000


class SQLRejected(ValueError):
    """The query was refused by a guard (not a database error)."""


_ALLOWED_ACTIONS = {sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ, sqlite3.SQLITE_FUNCTION}


def _authorizer(action, *_):
    return sqlite3.SQLITE_OK if action in _ALLOWED_ACTIONS else sqlite3.SQLITE_DENY


def _connect(db_path: Path, guarded: bool = True) -> sqlite3.Connection:
    con = sqlite3.connect(f"file:{db_path.as_posix()}?mode=ro", uri=True)
    if not guarded:  # trusted internal queries (schema introspection) only
        return con
    con.set_authorizer(_authorizer)
    steps = {"n": 0}

    def progress() -> int:
        steps["n"] += 1
        return 1 if steps["n"] * 1000 > MAX_VM_STEPS else 0  # non-zero aborts the query

    con.set_progress_handler(progress, 1000)
    return con


def validate(query: str) -> str:
    q = query.strip().rstrip(";").strip()
    if not q:
        raise SQLRejected("empty query")
    if ";" in q:
        raise SQLRejected("only a single statement is allowed")
    first = q.split(None, 1)[0].lower()
    if first not in ("select", "with"):
        raise SQLRejected("only read-only SELECT queries are allowed")
    return q


def run_query(db_path: Path, query: str) -> dict:
    q = validate(query)
    con = _connect(db_path)
    try:
        cur = con.execute(q)
        cols = [d[0] for d in cur.description or []]
        rows = cur.fetchmany(MAX_ROWS + 1)
    except sqlite3.DatabaseError as exc:
        msg = str(exc)
        if "not authorized" in msg or "interrupted" in msg:
            raise SQLRejected(msg) from exc
        raise
    finally:
        con.close()
    return {
        "columns": cols,
        "rows": [list(r) for r in rows[:MAX_ROWS]],
        "truncated": len(rows) > MAX_ROWS,
    }


def describe_schema(db_path: Path) -> str:
    con = _connect(db_path, guarded=False)
    try:
        tables = [r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table' ORDER BY name")]
        lines = []
        for t in tables:
            cols = con.execute(f"SELECT name, type FROM pragma_table_info('{t}')").fetchall()
            lines.append(f"{t}({', '.join(f'{c} {ty}' for c, ty in cols)})")
        meta = dict(con.execute("SELECT key, value FROM meta").fetchall()) if "meta" in tables else {}
    finally:
        con.close()
    out = "\n".join(lines)
    if meta.get("as_of_date"):
        out += f"\n\n-- data as of {meta['as_of_date']} (treat this as 'today'); dates are ISO strings 'YYYY-MM-DD'"
    out += "\n-- yield rate = pass_qty * 1.0 / input_qty ; days with input_qty = 0 are line stops"
    return out

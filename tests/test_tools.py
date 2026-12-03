"""Data layer: planted data, SQL guards, document search, ERP REST API."""

import pytest
from fastapi.testclient import TestClient

from enterprise_agent.erp_api import create_app, get_db_path
from enterprise_agent.knowledge import DocumentIndex, load_chunks, tokenize
from enterprise_agent.sql_tools import MAX_ROWS, SQLRejected, describe_schema, run_query


# --- planted data ---------------------------------------------------------------------------------
def test_planted_l3_spike(data_dir):
    out = run_query(data_dir / "factory.db",
                    "SELECT line_id, SUM(pass_qty)*1.0/SUM(input_qty) y FROM daily_yield "
                    "WHERE date BETWEEN '2026-11-23' AND '2026-11-29' GROUP BY line_id ORDER BY y")
    worst, rate = out["rows"][0]
    assert worst == "L3" and rate < 0.93
    assert all(r[1] > 0.96 for r in out["rows"][1:])


def test_planted_l5_stop(data_dir):
    out = run_query(data_dir / "factory.db",
                    "SELECT input_qty FROM daily_yield WHERE line_id='L5' AND date='2026-11-27'")
    assert out["rows"] == [[0]]


# --- SQL guards -----------------------------------------------------------------------------------
@pytest.mark.parametrize("query", [
    "DELETE FROM lines",
    "UPDATE lines SET name='x'",
    "DROP TABLE lines",
    "SELECT 1; DROP TABLE lines",
    "ATTACH DATABASE 'evil.db' AS e",
    "PRAGMA writable_schema = 1",
    "WITH x AS (SELECT 1) DELETE FROM lines",
    "INSERT INTO meta VALUES ('a','b')",
    "",
])
def test_sql_writes_rejected(data_dir, query):
    with pytest.raises(SQLRejected):
        run_query(data_dir / "factory.db", query)


def test_sql_row_cap(data_dir):
    out = run_query(data_dir / "factory.db", "SELECT * FROM daily_yield")
    assert len(out["rows"]) == MAX_ROWS and out["truncated"] is True


def test_sql_runaway_query_aborted(data_dir):
    with pytest.raises(SQLRejected):
        run_query(data_dir / "factory.db",
                  "WITH RECURSIVE c(x) AS (SELECT 1 UNION ALL SELECT x+1 FROM c) SELECT count(*) FROM c")


def test_schema_mentions_today(data_dir):
    s = describe_schema(data_dir / "factory.db")
    assert "daily_yield(" in s and "2026-11-30" in s


# --- document search ------------------------------------------------------------------------------
def test_tokenize_mixes_bigrams_and_codes():
    toks = tokenize("L3 焊錫橋接 SOLDER_BRIDGE")
    assert {"l3", "solder_bridge", "焊錫", "錫橋", "橋接"} <= set(toks)


@pytest.mark.parametrize("query,doc", [
    ("回焊爐 峰值溫度", "sop-reflow-profile"),
    ("鋼板 清潔 頻率 BBU", "sop-stencil-cleaning"),
    ("請購量 安全庫存", "inventory-policy"),
    ("P1 優先等級 良率連續", "ticket-policy"),
    ("L5 停線 輸送帶", "maintenance-schedule"),
    ("HIPOT 耐壓", "defect-handbook"),
])
def test_search_finds_right_document(query, doc):
    hits = DocumentIndex(load_chunks()).search(query, top_k=3)
    assert doc in [c.doc_id for c, _ in hits]


# --- ERP REST API ---------------------------------------------------------------------------------
@pytest.fixture()
def client(fresh_erp):
    app = create_app()
    app.dependency_overrides[get_db_path] = lambda: fresh_erp
    return TestClient(app)


def test_inventory_below_safety(client):
    parts = {p["part_no"] for p in client.get("/inventory", params={"below_safety_stock": "true"}).json()}
    assert parts == {"FAN-80MM", "PCB-650W"}
    assert client.get("/inventory/fan-80mm").json()["on_hand"] == 120
    assert client.get("/inventory/NOPE").status_code == 404


def test_ticket_lifecycle(client):
    body = {"line_id": "l3", "title": "L3 焊錫橋接異常", "description": "上週良率 91% 主要為 SOLDER_BRIDGE",
            "priority": "P1"}
    r = client.post("/tickets", json=body)
    assert r.status_code == 201 and r.json()["line_id"] == "L3"
    assert client.post("/tickets", json=body).status_code == 409  # duplicate open ticket
    assert len(client.get("/tickets", params={"line_id": "L3"}).json()) == 1


@pytest.mark.parametrize("patch,code", [({"line_id": "L9"}, 422), ({"priority": "P0"}, 422),
                                        ({"description": "short"}, 422)])
def test_ticket_validation(client, patch, code):
    body = {"line_id": "L1", "title": "x issue", "description": "a long enough description", "priority": "P2"}
    assert client.post("/tickets", json=body | patch).status_code == code

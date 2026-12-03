"""Generate the synthetic data: a fictional power-supply factory.

factory.db (the "MES"):   lines, products, defect_codes, daily_yield, defects, meta
erp.db     (the "ERP"):   parts (inventory), maintenance_tickets

All data is fictional and deterministic (fixed seed). A few patterns are planted on purpose
so evaluation questions have unambiguous answers:
  * line L3 suffers a SOLDER_BRIDGE spike from 2026-11-23 to 2026-11-29 (yield ~91%);
  * line L5 is stopped for maintenance on 2026-11-27 (zero input);
  * part FAN-80MM and part PCB-650W are below safety stock.

    python -m enterprise_agent.datagen        # writes data/factory.db and data/erp.db
"""

from __future__ import annotations

import random
import sqlite3
from datetime import date, timedelta
from pathlib import Path

AS_OF = date(2026, 11, 30)  # "today" for every question (a Monday)
DAYS = 60

LINES = [
    ("L1", "SMT-1 伺服器電源線", "PSU-3000T", "新北廠"),
    ("L2", "SMT-2 伺服器電源線", "PSU-3000T", "新北廠"),
    ("L3", "SMT-3 備援電池模組線", "BBU-5K", "新北廠"),
    ("L4", "組裝-1 電源架線", "RACK-33K", "桃園廠"),
    ("L5", "組裝-2 筆電變壓器線", "ADP-65W", "桃園廠"),
]

PRODUCTS = [
    ("PSU-3000T", "3kW 伺服器電源供應器", "伺服器電源"),
    ("BBU-5K", "5kW 備援電池模組", "備援電池"),
    ("RACK-33K", "33kW 電源架", "電源架"),
    ("ADP-65W", "65W 筆電變壓器", "消費性電源"),
]

DEFECT_CODES = [
    ("SOLDER_BRIDGE", "焊錫橋接（相鄰焊點短路）", "焊接"),
    ("COLD_JOINT", "冷焊／空焊", "焊接"),
    ("MISSING_PART", "缺件", "置件"),
    ("POLARITY", "極性反向", "置件"),
    ("HIPOT_FAIL", "耐壓測試失敗", "測試"),
    ("COSMETIC", "外觀刮傷", "外觀"),
]

BASE_DEFECT_WEIGHTS = {"SOLDER_BRIDGE": 2, "COLD_JOINT": 3, "MISSING_PART": 2, "POLARITY": 1,
                       "HIPOT_FAIL": 1, "COSMETIC": 3}

PARTS = [
    # part_no, name, on_hand, safety_stock, unit, lead_time_days
    ("FAN-80MM", "80mm 散熱風扇", 120, 300, "pcs", 14),
    ("CAP-470UF", "470uF 電解電容", 18000, 8000, "pcs", 21),
    ("PCB-650W", "650W 主機板 PCB", 450, 600, "pcs", 30),
    ("SOLDER-SAC305", "SAC305 錫膏", 85, 40, "kg", 7),
    ("CELL-18650", "18650 鋰電芯", 52000, 20000, "pcs", 45),
    ("STENCIL-BBU", "BBU 鋼板", 6, 4, "pcs", 10),
]

MES_SCHEMA = """
CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE lines (line_id TEXT PRIMARY KEY, name TEXT NOT NULL, product_id TEXT NOT NULL, site TEXT NOT NULL);
CREATE TABLE products (product_id TEXT PRIMARY KEY, name TEXT NOT NULL, family TEXT NOT NULL);
CREATE TABLE defect_codes (code TEXT PRIMARY KEY, description TEXT NOT NULL, category TEXT NOT NULL);
CREATE TABLE daily_yield (
    date TEXT NOT NULL, line_id TEXT NOT NULL, product_id TEXT NOT NULL,
    input_qty INTEGER NOT NULL, pass_qty INTEGER NOT NULL,
    PRIMARY KEY (date, line_id)
);
CREATE TABLE defects (
    date TEXT NOT NULL, line_id TEXT NOT NULL, defect_code TEXT NOT NULL, qty INTEGER NOT NULL,
    PRIMARY KEY (date, line_id, defect_code)
);
"""

ERP_SCHEMA = """
CREATE TABLE parts (
    part_no TEXT PRIMARY KEY, name TEXT NOT NULL, on_hand INTEGER NOT NULL,
    safety_stock INTEGER NOT NULL, unit TEXT NOT NULL, lead_time_days INTEGER NOT NULL
);
CREATE TABLE maintenance_tickets (
    ticket_id INTEGER PRIMARY KEY AUTOINCREMENT, line_id TEXT NOT NULL, title TEXT NOT NULL,
    description TEXT NOT NULL, priority TEXT NOT NULL, status TEXT NOT NULL DEFAULT 'open',
    created_at TEXT NOT NULL
);
"""


def _split_defects(rng: random.Random, total: int, weights: dict[str, float]) -> dict[str, int]:
    codes = list(weights)
    counts = dict.fromkeys(codes, 0)
    for _ in range(total):
        counts[rng.choices(codes, weights=[weights[c] for c in codes])[0]] += 1
    return {c: n for c, n in counts.items() if n}


def build_factory_db(path: Path, seed: int = 7) -> None:
    rng = random.Random(seed)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.unlink(missing_ok=True)
    con = sqlite3.connect(path)
    con.executescript(MES_SCHEMA)
    con.execute("INSERT INTO meta VALUES ('as_of_date', ?)", (AS_OF.isoformat(),))
    con.execute("INSERT INTO meta VALUES ('description', 'Fictional factory data for demo purposes')")
    con.executemany("INSERT INTO lines VALUES (?,?,?,?)", LINES)
    con.executemany("INSERT INTO products VALUES (?,?,?)", PRODUCTS)
    con.executemany("INSERT INTO defect_codes VALUES (?,?,?)", DEFECT_CODES)

    spike = (date(2026, 11, 23), date(2026, 11, 29))
    base_input = {"L1": 2400, "L2": 2300, "L3": 1500, "L4": 400, "L5": 5200}
    for d in range(DAYS):
        day = AS_OF - timedelta(days=DAYS - 1 - d)
        for line_id, _, product_id, _ in LINES:
            qty = int(base_input[line_id] * rng.uniform(0.9, 1.1))
            if day.weekday() == 6:  # Sundays run a single shift
                qty //= 2
            if line_id == "L5" and day == date(2026, 11, 27):
                qty = 0  # planned maintenance stop
            yield_rate = rng.uniform(0.972, 0.988)
            weights = dict(BASE_DEFECT_WEIGHTS)
            if line_id == "L3" and spike[0] <= day <= spike[1]:
                yield_rate = rng.uniform(0.900, 0.922)
                weights["SOLDER_BRIDGE"] = 25
            passed = round(qty * yield_rate)
            con.execute("INSERT INTO daily_yield VALUES (?,?,?,?,?)",
                        (day.isoformat(), line_id, product_id, qty, passed))
            for code, n in _split_defects(rng, qty - passed, weights).items():
                con.execute("INSERT INTO defects VALUES (?,?,?,?)", (day.isoformat(), line_id, code, n))
    con.commit()
    con.close()


def build_erp_db(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.unlink(missing_ok=True)
    con = sqlite3.connect(path)
    con.executescript(ERP_SCHEMA)
    con.executemany("INSERT INTO parts VALUES (?,?,?,?,?,?)", PARTS)
    con.commit()
    con.close()


def ensure_data(data_dir: Path) -> None:
    """Create the databases on first use."""
    if not (data_dir / "factory.db").exists():
        build_factory_db(data_dir / "factory.db")
    if not (data_dir / "erp.db").exists():
        build_erp_db(data_dir / "erp.db")


def main() -> None:
    from .config import Settings

    s = Settings.from_env()
    build_factory_db(s.factory_db)
    build_erp_db(s.erp_db)
    print(f"wrote {s.factory_db} and {s.erp_db}")


if __name__ == "__main__":
    main()

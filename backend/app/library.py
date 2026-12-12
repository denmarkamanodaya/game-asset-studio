"""Asset library: files under outputs/ + SQLite metadata."""
import json
import sqlite3
import time
from contextlib import closing

from .config import DB_PATH

SCHEMA = """
CREATE TABLE IF NOT EXISTS assets (
  id TEXT PRIMARY KEY, created REAL, saved INTEGER DEFAULT 0, name TEXT,
  asset_type TEXT, user_prompt TEXT, prompt TEXT, negative TEXT,
  seed INTEGER, cfg REAL, steps INTEGER, sampler TEXT, model TEXT, lora TEXT,
  width INTEGER, height INTEGER, grid_w INTEGER, grid_h INTEGER, palette TEXT, colors INTEGER,
  raw_path TEXT, pixel_path TEXT, preview_path TEXT, timings TEXT, extra TEXT
);
"""


def conn():
    c = sqlite3.connect(DB_PATH)
    c.row_factory = sqlite3.Row
    return c


def init():
    with closing(conn()) as c:
        c.executescript(SCHEMA); c.commit()


def insert(row: dict):
    row = {**row, "created": time.time(),
           "timings": json.dumps(row.get("timings", {})), "extra": json.dumps(row.get("extra", {}))}
    cols = ",".join(row); qs = ",".join("?" * len(row))
    with closing(conn()) as c:
        c.execute(f"INSERT INTO assets ({cols}) VALUES ({qs})", list(row.values())); c.commit()


def update(asset_id: str, **fields):
    for k in ("timings", "extra"):
        if k in fields and not isinstance(fields[k], str):
            fields[k] = json.dumps(fields[k])
    sets = ",".join(f"{k}=?" for k in fields)
    with closing(conn()) as c:
        c.execute(f"UPDATE assets SET {sets} WHERE id=?", [*fields.values(), asset_id]); c.commit()


def _row(r):
    d = dict(r); d["timings"] = json.loads(d["timings"] or "{}"); d["extra"] = json.loads(d["extra"] or "{}")
    return d


def get(asset_id: str):
    with closing(conn()) as c:
        r = c.execute("SELECT * FROM assets WHERE id=?", (asset_id,)).fetchone()
    return _row(r) if r else None


def list_saved(asset_type: str | None = None):
    q = "SELECT * FROM assets WHERE saved=1" + (" AND asset_type=?" if asset_type else "") + " ORDER BY created DESC"
    with closing(conn()) as c:
        return [_row(r) for r in c.execute(q, (asset_type,) if asset_type else ())]

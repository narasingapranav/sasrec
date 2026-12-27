"""Stock is authoritative in SQLite. Each reference identifies one movement."""
import sqlite3
from contextlib import closing
from pathlib import Path

DB = Path(__file__).resolve().parents[1] / "data/stock.sqlite3"


def stock(item, movement=None, db=DB):
    with closing(sqlite3.connect(db, timeout=5)) as conn, conn:
        conn.execute("""CREATE TABLE IF NOT EXISTS movements(
            reference TEXT PRIMARY KEY, item INTEGER NOT NULL,
            delta INTEGER NOT NULL, created TEXT DEFAULT CURRENT_TIMESTAMP)""")
        conn.execute("CREATE INDEX IF NOT EXISTS stock_item ON movements(item)")
        if movement:
            conn.execute("BEGIN IMMEDIATE")
        balance, count = conn.execute(
            "SELECT COALESCE(SUM(delta),0), COUNT(*) FROM movements WHERE item=?", (item,)
        ).fetchone()
        if not movement:
            return balance if count else None
        reference, delta = movement
        previous = conn.execute("SELECT item,delta FROM movements WHERE reference=?",
                                (reference,)).fetchone()
        if previous:
            if previous != (item, delta):
                raise ValueError("Movement reference already used with different details")
            return balance
        if balance + delta < 0:
            raise ValueError("Insufficient stock")
        conn.execute("INSERT INTO movements(reference,item,delta) VALUES(?,?,?)",
                     (reference, item, delta))
        return balance + delta

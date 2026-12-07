"""SQLite opening rules shared by the code cache: WAL, bounded waits, and recovery from a corrupt file.

The databases that use this hold DERIVED data only (parse results, symbol index), so a damaged file is moved aside and
rebuilt instead of failing every query.
"""
from __future__ import annotations

import os
import sqlite3

BUSY_TIMEOUT_MS = 2000
_CORRUPT = ("not a database", "malformed", "disk image")


def _open(path: str) -> sqlite3.Connection:
    con = sqlite3.connect(path, timeout=BUSY_TIMEOUT_MS / 1000)
    try:
        con.row_factory = sqlite3.Row
        con.execute(f"PRAGMA busy_timeout={BUSY_TIMEOUT_MS}")
        con.execute("PRAGMA journal_mode=WAL")  # readers never block on, or are blocked by, the writer
        con.execute("PRAGMA synchronous=NORMAL")
        con.execute("SELECT name FROM sqlite_master LIMIT 1").fetchall()  # forces the header to be read
    except BaseException:
        con.close()
        raise
    return con


def connect(path: str) -> sqlite3.Connection:
    os.makedirs(os.path.dirname(path), mode=0o700, exist_ok=True)
    try:
        return _open(path)
    except sqlite3.DatabaseError as exc:
        if not any(m in str(exc).lower() for m in _CORRUPT):  # e.g. "database is locked": never delete data for that
            raise
        for suffix in ("", "-wal", "-shm"):
            if os.path.exists(path + suffix):
                os.replace(path + suffix, path + ".corrupt" + suffix)
        return _open(path)

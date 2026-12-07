"""Where the code cache lives, and the shared parse cache (L2).

    <cache>/code.db                 parse results keyed by (content hash, language, parser version), shared by every
                                    repository, branch and worktree on the machine
    <cache>/repos/<worktree>.db     one symbol index per worktree (built from code.db: a copy, not a parse)

<cache> is $CONTEXTGATE_CACHE_DIR, else $XDG_CACHE_HOME/contextgate, else ~/.cache/contextgate. Everything here is derived
from your files and can be deleted at any time.
"""
from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import time
from typing import Any

from . import dbutil

DEFAULT_MAX_MB = 500


def cache_dir() -> str:
    explicit = os.environ.get("CONTEXTGATE_CACHE_DIR")
    if explicit:
        return os.path.abspath(os.path.expanduser(explicit))
    base = os.environ.get("XDG_CACHE_HOME") or os.path.join(os.path.expanduser("~"), ".cache")
    return os.path.join(base, "contextgate")


def index_path(root: str) -> str:
    """The symbol index of one worktree (stable per absolute path; nothing is written inside the repository)."""
    key = hashlib.sha1(os.fsencode(os.path.realpath(root))).hexdigest()[:16]
    return os.path.join(cache_dir(), "repos", f"{key}.db")


def remove_index(root: str) -> bool:
    path, removed = index_path(root), False
    for suffix in ("", "-wal", "-shm", ".lock"):
        if os.path.exists(path + suffix):
            os.remove(path + suffix)
            removed = True
    return removed


class ParseCache:
    """Never raises: a cache that cannot be read or written behaves like an empty one."""

    def __init__(self, path: str | None = None, max_mb: int = DEFAULT_MAX_MB) -> None:
        self.max_bytes = max_mb * 1024 * 1024
        self.con: sqlite3.Connection | None = None
        try:
            self.con = dbutil.connect(path or os.path.join(cache_dir(), "code.db"))
            self.con.execute("CREATE TABLE IF NOT EXISTS parsed(blob_id TEXT, lang TEXT, parser_v INTEGER, "
                             "payload TEXT, last_used REAL, PRIMARY KEY(blob_id, lang, parser_v))")
            self.con.commit()
        except (sqlite3.Error, OSError):
            self.close()

    def get(self, blob: str, lang: str, parser_v: int) -> dict[str, Any] | None:
        if self.con is None:
            return None
        try:
            row = self.con.execute("SELECT payload FROM parsed WHERE blob_id=? AND lang=? AND parser_v=?",
                                   (blob, lang, parser_v)).fetchone()
            return json.loads(row["payload"]) if row else None
        except (sqlite3.Error, ValueError):
            return None

    def put(self, blob: str, lang: str, parser_v: int, payload: dict[str, Any]) -> None:
        if self.con is None:
            return
        try:
            with self.con:  # one short transaction: other processes are never held up for long
                self.con.execute("INSERT OR REPLACE INTO parsed VALUES(?,?,?,?,?)",
                                 (blob, lang, parser_v, json.dumps(payload), time.time()))
        except sqlite3.Error:
            pass

    def touch(self, keys: list[tuple[str, str, int]]) -> None:
        """Mark entries as recently used (batched, once per refresh)."""
        if self.con is None or not keys:
            return
        try:
            with self.con:
                now = time.time()
                self.con.executemany("UPDATE parsed SET last_used=? WHERE blob_id=? AND lang=? AND parser_v=?",
                                     [(now, *k) for k in keys])
        except sqlite3.Error:
            pass

    def evict(self) -> int:
        """Drop the least recently used quarter once the data outgrows the size limit; returns rows dropped."""
        if self.con is None:
            return 0
        try:
            size = self.con.execute("SELECT COALESCE(SUM(LENGTH(payload)), 0) FROM parsed").fetchone()[0]
            if size <= self.max_bytes:
                return 0
            n = max(1, self.con.execute("SELECT COUNT(*) FROM parsed").fetchone()[0] // 4)
            with self.con:
                self.con.execute("DELETE FROM parsed WHERE rowid IN (SELECT rowid FROM parsed ORDER BY last_used LIMIT ?)", (n,))
            return n
        except sqlite3.Error:
            return 0

    def close(self) -> None:
        if self.con is not None:
            try:
                self.con.close()
            except sqlite3.Error:
                pass
            self.con = None

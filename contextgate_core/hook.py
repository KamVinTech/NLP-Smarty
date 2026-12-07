"""
Claude Code `UserPromptSubmit` hook: injects a budgeted <retrieved_context> capsule before Turn 1.

stdin : hook JSON {"session_id", "prompt", "cwd", ...}
stdout: {"hookSpecificOutput": {"hookEventName": "UserPromptSubmit", "additionalContext": "..."}} or nothing
Design rules: fail-open (always exit 0, never block a prompt), stdlib-only fast path (no spaCy/pipeline import),
session ledger so a symbol is never injected twice, silence below the confidence gate.

Register in .claude/settings.json:
  {"hooks": {"UserPromptSubmit": [{"hooks": [{"type": "command", "command": "python3 /abs/path/smarty_hook.py"}]}]}}
"""

from __future__ import annotations

import json
import os
import re
import signal
import sqlite3
import sys
import time

os.environ.setdefault("SMARTY_LIGHT_TOKENS", "1")  # must precede repo_indexer: skip the heavy BPE estimator import

from . import codecache  # noqa: E402
from . import repo_indexer as ri  # noqa: E402

FIRST_TURN_BUDGET = 450
FOLLOWUP_BUDGET = 250
MIN_QUERY_TERMS = 2
MAX_LEDGER = 200
LEDGER_TTL_S = 7 * 24 * 3600
REFRESH_MS = 120.0          # time-box for bringing the index up to date before answering
HARD_TIMEOUT_S = 2.0        # whatever happens, the prompt is released (with no context) after this
BREAKER_STRIKES = 3         # this many slow refreshes within BREAKER_WINDOW_S ...
BREAKER_WINDOW_S = 600.0    # ... and inline refreshing stops for the same period (a background process indexes instead)
LOG_MAX_BYTES = 512 * 1024
COLD_INLINE_MAX_FILES = 500  # a repo with no index yet is indexed inside the hook only if it is this small


class HookTimeout(BaseException):  # not an Exception: inner fail-open handlers must not swallow it
    pass


def breaker_open(root: str) -> bool:
    con = ri._connect(root)
    try:
        return time.time() < float(ri.get_meta(con, "breaker_until", "0"))
    finally:
        con.close()


def record_refresh(root: str, refresh: dict) -> None:
    """Count slow refreshes; trip the breaker on the third inside the window, reset on a fast one."""
    if not refresh or refresh.get("locked"):
        return
    con = ri._connect(root)
    try:
        now = time.time()
        slow = bool(refresh.get("partial")) or refresh.get("ms", 0) > 2 * REFRESH_MS
        strikes = [t for t in json.loads(ri.get_meta(con, "strikes", "[]")) if now - t < BREAKER_WINDOW_S] if slow else []
        if slow:
            strikes.append(now)
        if len(strikes) >= BREAKER_STRIKES:
            ri._set_meta(con, "breaker_until", str(now + BREAKER_WINDOW_S))
            strikes = []
        ri._set_meta(con, "strikes", json.dumps(strikes))
        con.commit()
    finally:
        con.close()


def too_big_to_index_inline(root: str) -> bool:
    """True when there is no index yet and building one would hold the prompt up: hand it to the background instead."""
    con = ri._connect(root)
    try:
        if ri.get_meta(con, "refreshed_at"):
            return False
    finally:
        con.close()
    return sum(1 for _ in zip(range(COLD_INLINE_MAX_FILES + 1), ri.iter_repo_files(root))) > COLD_INLINE_MAX_FILES


def log_run(entry: dict) -> None:
    """Timings and outcome only (never the prompt or file names). `smarty doctor` summarises it."""
    try:
        path = os.path.join(codecache.cache_dir(), "hook.log")
        os.makedirs(os.path.dirname(path), mode=0o700, exist_ok=True)
        if os.path.exists(path) and os.path.getsize(path) > LOG_MAX_BYTES:
            os.replace(path, path + ".1")
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry) + "\n")
    except OSError:
        pass


def _ledger_path(root: str, session_id: str) -> str:
    sid = re.sub(r"[^A-Za-z0-9_.-]", "_", session_id or "default")[:64]
    d = os.path.join(root, ri.INDEX_DIR, "sessions")
    os.makedirs(d, exist_ok=True)
    return os.path.join(d, f"{sid}.json")


def _load(path: str) -> dict:
    try:
        with open(path) as f:
            data = json.load(f)
        if isinstance(data, dict) and isinstance(data.get("delivered"), list):
            return data
    except (OSError, ValueError):
        pass
    return {"turns": 0, "delivered": []}


def _gc(root: str) -> None:
    d = os.path.join(root, ri.INDEX_DIR, "sessions")
    now = time.time()
    try:
        for fn in os.listdir(d):
            p = os.path.join(d, fn)
            if now - os.path.getmtime(p) > LEDGER_TTL_S:
                os.remove(p)
    except OSError:
        pass


_WRAPPERS = re.compile(r"<(system-reminder|ide_[a-z_]+|command-[a-z-]+|bash-(?:input|stdout|stderr))>.*?</\1>", re.S)


def clean_prompt(prompt: str) -> str:
    """Drop harness-injected wrappers (worktree notices, IDE context, ...) so only what the user typed is searched."""
    return _WRAPPERS.sub(" ", prompt).strip()


def process(event: dict) -> dict | None:
    """Return the hook output dict, or None to stay silent."""
    prompt = event.get("prompt")
    if isinstance(prompt, str):
        prompt = clean_prompt(prompt)
    cwd = event.get("cwd") or os.getcwd()
    if not isinstance(prompt, str) or not prompt.strip() or prompt.lstrip().startswith("/"):
        return None
    # project root: explicit override > Claude Code's project dir (cwd may be a subdirectory) > event cwd
    root = os.path.abspath(os.environ.get("SMARTY_ROOT") or os.environ.get("CLAUDE_PROJECT_DIR") or cwd)
    if len(ri.tokenize(prompt, drop_stop=True)) < MIN_QUERY_TERMS:
        return None

    if too_big_to_index_inline(root):
        ri.spawn_background_refresh(root)
        log_run({"ts": round(time.time(), 1), "repo": os.path.basename(codecache.index_path(root)), "ms": 0,
                 "reason": "indexing"})
        return None  # no turn is recorded: the next prompt is still treated as the first one

    lp = _ledger_path(root, str(event.get("session_id") or "default"))
    ledger = _load(lp)
    first = ledger["turns"] == 0
    delivered = [tuple(x) for x in ledger["delivered"] if isinstance(x, list) and len(x) == 2]
    started = time.monotonic()
    tripped = breaker_open(root)
    out = ri.build_capsule(root, prompt, token_budget=FIRST_TURN_BUDGET if first else FOLLOWUP_BUDGET,
                           k=5 if first else 3, exclude=delivered, auto_refresh=not tripped, refresh_ms=REFRESH_MS)
    refreshed = out.get("refresh") or {}
    try:
        record_refresh(root, refreshed)
    except sqlite3.Error:  # bookkeeping only: never lose a capsule that is already built
        pass
    if tripped or out.get("pending") or refreshed.get("partial"):
        ri.spawn_background_refresh(root)  # finish what did not fit; the next prompt sees it
    log_run({"ts": round(time.time(), 1), "repo": os.path.basename(codecache.index_path(root)),
             "ms": int((time.monotonic() - started) * 1000), "refresh_ms": refreshed.get("ms"),
             "pending": out.get("pending", 0), "breaker": tripped, "reason": out["reason"]})
    ledger["turns"] += 1
    if out["reason"] == "ok":
        ledger["delivered"] = (ledger["delivered"] + [list(d) for d in out.get("delivered", [])])[-MAX_LEDGER:]
    try:
        with open(lp, "w") as f:
            json.dump(ledger, f)
        if first:
            _gc(root)
    except OSError:
        pass
    if out["reason"] != "ok" or not out["capsule"]:
        return None
    return {"hookSpecificOutput": {"hookEventName": "UserPromptSubmit", "additionalContext": out["capsule"]}}


def _on_alarm(signum, frame) -> None:
    raise HookTimeout()


def main() -> int:
    armed = hasattr(signal, "setitimer")
    try:
        if armed:
            signal.signal(signal.SIGALRM, _on_alarm)
            signal.setitimer(signal.ITIMER_REAL, HARD_TIMEOUT_S)
        event = json.loads(sys.stdin.read() or "{}")
        result = process(event if isinstance(event, dict) else {})
        if armed:
            signal.setitimer(signal.ITIMER_REAL, 0)
        if result:
            sys.stdout.write(json.dumps(result))
    except HookTimeout:
        log_run({"ts": round(time.time(), 1), "reason": "timeout", "ms": int(HARD_TIMEOUT_S * 1000)})
    except Exception as exc:  # fail-open: a broken hook must never block the user's prompt
        log_run({"ts": round(time.time(), 1), "reason": "error", "error": type(exc).__name__})
        sys.stderr.write(f"[nlp-smarty hook] ignored error: {exc}\n")
    finally:
        if armed:
            signal.setitimer(signal.ITIMER_REAL, 0)
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Claude Code status line: records what this session has cost and shows the feature's spend against its budget.

Registered by `smarty init --statusline`. Claude Code sends session JSON on stdin; the session cost is Claude Code's own
estimate (`cost.total_cost_usd`, list price). Nothing from your conversation is read or stored. Fails silent: a broken
status line shows nothing rather than an error. Documented: https://code.claude.com/docs/en/statusline
"""
from __future__ import annotations

import json
import os
import sys
import urllib.parse
from typing import Any

from . import budget
from . import ledger as lg

_COLORS = {"ok": "\033[32m", "warning": "\033[33m", "limit": "\033[31m", "paused": "\033[31m"}


def through_local_proxy() -> bool:
    """Then the proxy already counts every request of this session, so the session total must not be added again."""
    base = os.environ.get("ANTHROPIC_BASE_URL") or ""
    return urllib.parse.urlsplit(base).hostname in ("127.0.0.1", "localhost", "::1")


def render(data: dict[str, Any], ledger: Any) -> str:
    workspace = data.get("workspace") or {}
    root = workspace.get("project_dir") or data.get("cwd")
    cost = (data.get("cost") or {}).get("total_cost_usd")
    session = data.get("session_id")
    feature = budget.resolve(root)
    if session and isinstance(cost, (int, float)) and cost >= 0:
        ledger.record_session(str(session), feature, float(cost), (data.get("model") or {}).get("id"), through_local_proxy())
    spent = ledger.spent(feature)
    row = ledger.budgets().get(feature)
    if row is None:
        text = f"{feature} ${spent:.2f} spent, no budget set"
    else:
        pct = 100 * spent / row["usd"] if row["usd"] else 100
        state = budget.state(spent, row)
        label = {"limit": " OVER BUDGET", "paused": " PAUSED"}.get(state, "")
        text = f"{feature} ${spent:.2f} / ${row['usd']:.2f} ({pct:.0f}%){label}"
        if "NO_COLOR" not in os.environ:
            text = f"{_COLORS[state]}{text}\033[0m"
    if isinstance(cost, (int, float)):
        text += f"  session ${cost:.2f}"
    return text


def main() -> int:
    try:
        data = json.loads(sys.stdin.read() or "{}")
        ledger = lg.Ledger(os.environ.get("SMARTY_LEDGER") or lg.DEFAULT_PATH, timeout=0.5)
        try:
            print(render(data if isinstance(data, dict) else {}, ledger))
        finally:
            ledger.close()
    except Exception:  # a status line must never print a traceback into the user's terminal
        pass
    return 0


if __name__ == "__main__":
    sys.exit(main())

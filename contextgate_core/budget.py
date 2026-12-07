"""Spend against a budget, per feature.

Where the money figures come from (never estimated by this project):
  * Claude Code sessions: the session cost Claude Code itself reports to the status line (`smarty init --statusline`).
  * Proxied requests (`smarty serve`): the provider's usage multiplied by the price table in `pricing`.
A session that went through the proxy is counted once (from the proxy). All figures are list-price estimates; on a
subscription they are not what you are billed.

A request or session belongs to the first of: `X-ContextGate-Feature` header or `/f/<name>` base URL (proxy),
`--feature` (proxy) or `$CONTEXTGATE_FEATURE` (status line), the repository's mapping (`smarty budget use <name>`),
else "unassigned". Branch names are never used: they are renamed, reused and often unrelated to a feature.
"""
from __future__ import annotations

import json
import os
import re
import statistics
import time
from typing import Any

from . import pricing

UNASSIGNED = "unassigned"
WARN_AT = 0.8
MIN_HISTORY_DAYS = 2.0  # no "lasts N more days" forecast from less history than this: it would be noise
_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}\Z")


def valid_name(name: str | None) -> bool:
    return bool(name) and _NAME.match(name or "") is not None


def config_path() -> str:
    return os.environ.get("CONTEXTGATE_CONFIG") or os.path.join(os.path.expanduser("~"), ".contextgate", "config.json")


def load_config() -> dict[str, Any]:
    try:
        with open(config_path(), encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def map_repository(root: str, feature: str) -> None:
    path = config_path()
    config = load_config()
    if os.path.exists(path) and not config:
        raise ValueError(f"{path} is not a JSON object; fix or remove it first")
    config.setdefault("features", {})[os.path.realpath(root)] = feature
    os.makedirs(os.path.dirname(path), mode=0o700, exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2)
    os.replace(tmp, path)


def feature_for_path(path: str | None) -> str | None:
    """The feature mapped to this directory or its closest mapped parent."""
    mapping = load_config().get("features")
    if not path or not isinstance(mapping, dict):
        return None
    here = os.path.realpath(path)
    best = max((r for r in mapping if here == r or here.startswith(r.rstrip(os.sep) + os.sep)), key=len, default=None)
    return mapping[best] if best and valid_name(mapping[best]) else None


def resolve(root: str | None, explicit: str | None = None) -> str:
    for candidate in (explicit, os.environ.get("CONTEXTGATE_FEATURE")):
        if valid_name(candidate):
            return candidate  # type: ignore[return-value]
    return feature_for_path(root) or UNASSIGNED


def state(spent: float, row: Any) -> str:
    """ok | warning | limit | paused | none (no budget set)."""
    if row is None:
        return "none"
    if row["paused"]:
        return "paused"
    if spent >= row["usd"]:
        return "limit"
    return "warning" if spent >= WARN_AT * row["usd"] else "ok"


def blocks(ledger: Any, feature: str) -> str | None:
    """Why the proxy must refuse a request for this feature, or None. Only paused budgets and opt-in hard limits do."""
    row = ledger.budgets().get(feature)
    if row is None:
        return None
    if row["paused"]:
        return f"ContextGate: the budget for '{feature}' is paused. Run `smarty budget resume {feature}` to continue."
    if row["hard_limit"]:
        spent = ledger.spent(feature)
        if spent >= row["usd"]:
            return (f"ContextGate: the hard budget for '{feature}' is used up (${spent:.2f} of ${row['usd']:.2f}). "
                    f"Raise it with `smarty budget set {feature} --usd <amount> --hard`, or remove --hard.")
    return None


def _split(rows: list[Any], prices: dict) -> dict[str, float]:
    parts = {"fresh input": 0.0, "cache reads": 0.0, "cache writes": 0.0, "output": 0.0}
    for r in rows:
        prompt, read, write = r["up_prompt_tokens"] or 0, r["up_cache_read_tokens"] or 0, r["up_cache_write_tokens"] or 0
        p = pricing.lookup(r["model"], prompt, prices)
        if p is None:
            continue
        hour = min(r["up_cache_write_1h_tokens"] or 0, write)
        parts["fresh input"] += max(0, prompt - read - write) * p["input"] / 1e6
        parts["cache reads"] += read * p["cache_read"] / 1e6
        parts["cache writes"] += ((write - hour) * p["cache_write_5m"] + hour * p["cache_write_1h"]) / 1e6
        parts["output"] += (r["up_completion_tokens"] or 0) * p["output"] / 1e6
    return parts


def report(ledger: Any, feature: str, prices: dict | None = None) -> dict[str, Any]:
    rows = ledger.feature_rows(feature)
    sessions = ledger.sessions(feature)
    budget = ledger.budgets().get(feature)
    spent = ledger.spent(feature)
    week = time.time() - 7 * 86400
    recent = (sum(r["cost_usd"] or 0 for r in rows if r["ts"] >= week)
              + sum(s["cost_last"] + s["cost_carried"] for s in sessions if not s["proxied"] and s["updated"] >= week))
    priced = [r["cost_usd"] for r in rows if r["cost_usd"] is not None]
    out: dict[str, Any] = {
        "feature": feature, "spent_usd": round(spent, 6), "budget_usd": budget["usd"] if budget else None,
        "state": state(spent, budget), "hard_limit": bool(budget["hard_limit"]) if budget else False,
        "claude_code_sessions": sum(1 for s in sessions if not s["proxied"] and s["cost_last"] + s["cost_carried"] > 0),
        "proxied_requests": len(rows), "unpriced_requests": sum(1 for r in rows if r["cost_usd"] is None and r["up_prompt_tokens"]),
        "typical_request_usd": round(statistics.median(priced[-50:]), 6) if priced else None,
        "last_7_days_usd": round(recent, 6),
    }
    if budget:
        out["remaining_usd"] = round(max(0.0, budget["usd"] - spent), 6)
        started = [r["ts"] for r in rows] + [s["first_seen"] for s in sessions]
        days = min(7.0, (time.time() - min(started)) / 86400) if started else 0.0
        out["days_left_at_this_rate"] = (round(out["remaining_usd"] / (recent / days), 1)
                                         if recent > 0 and days >= MIN_HISTORY_DAYS else None)
    if rows:
        out["cost_split"] = {k: round(v, 6) for k, v in _split(rows, prices or pricing.DEFAULT_PRICES).items()}
    return out


def features(ledger: Any) -> list[str]:
    seen = set(ledger.budgets())
    seen.update(s["feature"] for s in ledger.sessions())
    seen.update(r["feature"] for r in ledger.rows() if r["feature"])
    return sorted(seen)


def format_report(r: dict[str, Any]) -> str:
    head = f"{r['feature']:<24} ${r['spent_usd']:.2f}"
    if r["budget_usd"] is not None:
        head += (f" of ${r['budget_usd']:.2f} ({100 * r['spent_usd'] / r['budget_usd'] if r['budget_usd'] else 100:.0f}%)"
                 f"  [{r['state']}{', hard limit' if r['hard_limit'] else ''}]")
    lines = [head]
    parts = []
    if r["claude_code_sessions"]:
        parts.append(f"{r['claude_code_sessions']} Claude Code session{'s' if r['claude_code_sessions'] != 1 else ''}")
    if r["proxied_requests"]:
        parts.append(f"{r['proxied_requests']} proxied requests")
    if r["typical_request_usd"] is not None:
        parts.append(f"a typical proxied request costs ${r['typical_request_usd']:.4f}")
    if parts:
        lines.append("    " + "  |  ".join(parts))
    split = r.get("cost_split")
    if split and sum(split.values()) > 0:
        total = sum(split.values())
        lines.append("    where proxied cost goes: " + " | ".join(f"{k} {100 * v / total:.0f}%" for k, v in split.items()))
    if r.get("days_left_at_this_rate") is not None:
        lines.append(f"    at the recent rate the budget lasts about {r['days_left_at_this_rate']} more days")
    if r["unpriced_requests"]:
        lines.append(f"    {r['unpriced_requests']} requests used a model with no price: NOT included (add it to prices.json)")
    return "\n".join(lines)

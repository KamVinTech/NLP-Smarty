#!/usr/bin/env python3
"""What did the gate change, and what did it leave alone? Replays a `smarty serve --record` file and diffs every block.

    ~/contextgate-venv/bin/python tools/traffic_report.py RECORDING.jsonl [--profile strict] [--out report.md]

Local only (no network). The report quotes snippets of your prompts: it is written with mode 0600, keep it private.
The gate is deterministic, so replaying with the profile the proxy ran with reproduces what was forwarded.
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import re
import sys

from contextgate_core import estimate_tokens, gate_request

ORDER = ["typed user text", "tool definitions: descriptions", "tool definitions: names + JSON structure", "system prompt",
         "harness <system-reminder> text", "tool results", "assistant text", "assistant tool calls", "thinking", "other"]
CWD = re.compile(r"[Ww]orking directory(?: is)?:?\s*\**\s*`?(/[^\s`<>\"\\]+)")


def tok(x) -> int:
    if not x:
        return 0
    return estimate_tokens(x if isinstance(x, str) else json.dumps(x, separators=(",", ":"), ensure_ascii=False))


def text_of(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(b.get("text", "") for b in content if isinstance(b, dict))
    return ""


def descriptions(node):
    if isinstance(node, dict):
        for k, v in node.items():
            if k == "description" and isinstance(v, str):
                yield v
            else:
                yield from descriptions(v)
    elif isinstance(node, list):
        for v in node:
            yield from descriptions(v)


def blocks(body: dict):
    """(category, value) in a fixed order. The gate keeps the block layout, so original and gated lists line up."""
    sysv = body.get("system")
    if sysv:
        yield "system prompt", text_of(sysv)
    tools = body.get("tools") or []
    descs = list(descriptions(tools))
    for d in descs:
        yield "tool definitions: descriptions", d
    if tools:
        yield "tool definitions: names + JSON structure", ("#struct", max(tok(tools) - sum(tok(d) for d in descs), 0))
    for m in body.get("messages") or []:
        role, content = m.get("role"), m.get("content")
        for b in ([{"type": "text", "text": content}] if isinstance(content, str) else content or []):
            kind = b.get("type")
            if role in ("system", "developer"):
                yield "system prompt", b.get("text", "")
            elif role == "tool" or kind == "tool_result":
                yield "tool results", text_of(b.get("content", b.get("text", "")))
            elif kind == "text":
                t = b.get("text", "")
                if t.lstrip().startswith("<system-reminder"):
                    yield "harness <system-reminder> text", t
                else:
                    yield ("typed user text" if role == "user" else "assistant text"), t
            elif kind == "tool_use":
                yield "assistant tool calls", json.dumps(b.get("input", {}), ensure_ascii=False)
            elif kind == "thinking":
                yield "thinking", b.get("thinking", "")
            else:
                yield "other", json.dumps(b, ensure_ascii=False)


def repo_of(body: dict) -> str:
    hay = text_of(body.get("system")) + "\n" + "\n".join(text_of(m.get("content")) for m in (body.get("messages") or [])[:3])
    m = CWD.search(hay)
    return m.group(1).rstrip(".,)") if m else "(repo not stated in request)"


def snippet(s: str, n: int = 300) -> str:
    s = " ".join(s.split())
    return s if len(s) <= n else s[:n] + " …"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("recording")
    ap.add_argument("--profile", default="strict", choices=("strict", "balanced", "aggressive"))
    ap.add_argument("--out", help="write Markdown here (default: stdout)")
    ap.add_argument("--examples", type=int, default=10, help="distinct before/after examples per repo")
    a = ap.parse_args(argv)

    repos: dict = {}
    bad = 0
    with open(os.path.expanduser(a.recording), encoding="utf-8") as f:
        for line in f:
            try:
                row = json.loads(line)
                body = row.get("body", row)
                assert isinstance(body.get("messages"), list)
            except Exception:
                bad += 1
                continue
            r = repos.setdefault(repo_of(body), {"n": 0, "changed_requests": 0, "fallbacks": 0, "errors": 0,
                                                 "cat": collections.defaultdict(lambda: [0, 0, 0]), "ex": {}})
            res = gate_request(body, a.profile)
            r["n"] += 1
            r["changed_requests"] += bool(res.applied)
            r["fallbacks"] += res.fallbacks
            r["errors"] += bool(res.error)
            for (cat, old), (_, new) in zip(blocks(body), blocks(res.body)):
                c = r["cat"][cat]
                if isinstance(old, tuple):          # JSON structure: measured, never rewritten
                    c[0] += old[1]
                    c[1] += old[1]
                    continue
                c[0] += tok(old)
                c[1] += tok(new)
                if old != new:
                    c[2] += 1
                    r["ex"].setdefault((cat, old), new)

    out = [f"# Gate report: `{os.path.basename(a.recording)}`, profile `{a.profile}`", "",
           "Token counts are estimates, summed over every request (history is re-sent, and billed, on each one).",
           "Cached tokens cost far less than fresh ones, so token savings overstate money savings.", ""]
    if not repos:
        out.append("No chat requests found in the recording.")
    for name, r in sorted(repos.items(), key=lambda kv: -kv[1]["n"]):
        before = sum(c[0] for c in r["cat"].values())
        after = sum(c[1] for c in r["cat"].values())
        out += [f"## {name}", "",
                f"- Requests: {r['n']}; changed by the gate: {r['changed_requests']}",
                f"- Estimated input tokens: {before:,} before, {after:,} after, **{before - after:,} saved "
                f"({100 * (before - after) / max(before, 1):.2f}%)**",
                f"- Safety fallbacks to original text: {r['fallbacks']}; gate errors (original forwarded): {r['errors']}", "",
                "| Part of the request | Tokens before | Share | Tokens saved | Blocks rewritten |",
                "|---|---:|---:|---:|---:|"]
        for cat in ORDER:
            if cat in r["cat"]:
                b, f_, n = r["cat"][cat]
                out.append(f"| {cat} | {b:,} | {100 * b / max(before, 1):.1f}% | {b - f_:,} | {n} |")
        out += ["", f"### What was rewritten ({len(r['ex'])} distinct blocks)", ""]
        if not r["ex"]:
            out.append("Nothing. Every request was forwarded exactly as received.")
        for (cat, old), new in list(r["ex"].items())[: a.examples]:
            # show only the part that differs, with a little context
            i = next((k for k, (x, y) in enumerate(zip(old, new)) if x != y), min(len(old), len(new)))
            i = max(i - 80, 0)
            out += [f"**{cat}** ({tok(old) - tok(new)} tokens saved)", "", f"- before: `{snippet(old[i:]).replace('`', '´')}`",
                    f"- after: `{snippet(new[i:]).replace('`', '´')}`", ""]
        out.append("")
    if bad:
        out.append(f"{bad} lines were skipped (not chat requests).")
    text = "\n".join(out) + "\n"
    if a.out:
        fd = os.open(os.path.expanduser(a.out), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
        print(f"wrote {a.out}")
    else:
        sys.stdout.write(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())

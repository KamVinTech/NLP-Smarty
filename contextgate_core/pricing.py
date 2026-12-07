"""Price table and request cost.

Shipped Claude prices are USD per million tokens as published on PRICES_DATE at
https://platform.claude.com/docs/en/about-claude/pricing. They go out of date: override them with a JSON file at
`~/.contextgate/prices.json` (or `$CONTEXTGATE_PRICES`):

    {"claude-opus-5-5": {"input": 4, "output": 20, "cache_write_5m": 5, "cache_write_1h": 8, "cache_read": 0.2}}

A model that is not listed is left UNPRICED (never guessed). Not modelled: fast mode, US-only inference (x1.1),
batch discounts, server-tool fees and negotiated discounts. On a Claude subscription these are list-price equivalents,
not what you are billed.
"""
from __future__ import annotations

import json
import os
import re

PRICES_DATE = "2026-12-07"
FIELDS = ("input", "output", "cache_write_5m", "cache_write_1h", "cache_read")


def _p(input_: float, output: float, read: float | None = None) -> dict[str, float]:
    """Cache writes are 1.25x (5 min) and 2x (1 h) the input price; reads are 0.1x unless the model says otherwise."""
    return {"input": input_, "output": output, "cache_write_5m": input_ * 1.25, "cache_write_1h": input_ * 2,
            "cache_read": input_ * 0.1 if read is None else read}


DEFAULT_PRICES: dict[str, dict[str, float]] = {
    "claude-fable-5-2": _p(8, 40, 0.20),
    "claude-mythos-5-2": _p(8, 40, 0.20),
    "claude-fable-5-1": _p(10, 50, 0.25),
    "claude-mythos-5-1": _p(10, 50, 0.25),
    "claude-fable-5": _p(10, 50),
    "claude-mythos-5": _p(10, 50),
    "claude-opus-5-5": _p(4, 20, 0.20),
    "claude-opus-5": _p(5, 25),
    "claude-opus-4-8": _p(5, 25),
    "claude-opus-4-7": _p(5, 25),
    "claude-opus-4-6": _p(5, 25),
    "claude-opus-4-5": _p(5, 25),
    "claude-sonnet-5-5": _p(2, 10, 0.10),
    "claude-sonnet-5": _p(2, 10),
    "claude-sonnet-4-6": _p(3, 15),
    "claude-haiku-5-5": _p(0.10, 0.50),
    "claude-haiku-4-5": _p(1, 5),
}
LONG_PROMPT = {"claude-haiku-5-5": (100_000, _p(0.50, 2.50))}  # a longer prompt is billed entirely at the higher price


def default_override_path() -> str:
    return os.environ.get("CONTEXTGATE_PRICES") or os.path.join(os.path.expanduser("~"), ".contextgate", "prices.json")


def load(path: str | None = None) -> dict[str, dict[str, float]]:
    """Shipped prices with the user's file on top. A broken file raises ValueError (never silently priced wrong)."""
    prices = dict(DEFAULT_PRICES)
    path = path or default_override_path()
    if not os.path.exists(path):
        return prices
    with open(path, encoding="utf-8") as f:
        user = json.load(f)
    for model, entry in user.items():
        missing = [k for k in FIELDS if not isinstance(entry.get(k), (int, float)) or entry[k] < 0]
        if missing:
            raise ValueError(f"{path}: {model} needs non-negative numbers for {', '.join(missing)}")
        prices[model] = {k: float(entry[k]) for k in FIELDS}
    return prices


def lookup(model: str | None, prompt_tokens: int, prices: dict[str, dict[str, float]]) -> dict[str, float] | None:
    if not model:
        return None
    name = re.sub(r"-\d{8}$", "", model)  # dated snapshot ids price like the model
    if name in LONG_PROMPT and prompt_tokens > LONG_PROMPT[name][0] and prices.get(name) == DEFAULT_PRICES.get(name):
        return LONG_PROMPT[name][1]
    return prices.get(model) or prices.get(name)


def request_cost(model: str | None, prompt: int, output: int, cache_read: int = 0, cache_write: int = 0,
                 cache_write_1h: int = 0, prices: dict | None = None) -> float | None:
    """USD for one request from the provider's usage. `prompt` is ALL input (fresh + cache reads + cache writes) and
    `cache_write` all cache writes, of which `cache_write_1h` used the one-hour cache. None if the model is unpriced."""
    p = lookup(model, prompt, DEFAULT_PRICES if prices is None else prices)
    if p is None:
        return None
    fresh = max(0, prompt - cache_read - cache_write)
    one_hour = min(cache_write_1h, cache_write)
    return (fresh * p["input"] + cache_read * p["cache_read"] + (cache_write - one_hour) * p["cache_write_5m"]
            + one_hour * p["cache_write_1h"] + output * p["output"]) / 1_000_000

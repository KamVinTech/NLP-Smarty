# ContextGate v2: architecture (HLD + LLD)

Status: proposal, revised 2026-12-05 after an external review (disposition in Appendix A). Nothing here is implemented yet
except the M0 fixes noted below. Current release: `contextgate-core` 0.6.0.

## 0. Why change the architecture

The design below follows from measurements on real Claude Code traffic, not from assumptions.

| Measured | Value | Consequence |
|---|---|---|
| Cost split of a real session (`NLP-Learning`, 35 requests, provider usage, weights 1 / 1.25 / 0.1 / 5) | cache reads 51%, output 25%, cache writes 23%, fresh input 0.6% | Text compression can reach at most ~0.6% of cost |
| Gate `strict` savings on that session | 0.016% of prompt tokens | Compression is not the product |
| Typed prompt share of a request | 0.0-0.1% | Same |
| Tool definitions share of a request | 40-55% | The fixed prefix is big but cached; it is a configuration problem, not a compression problem |
| Exploration calls with the repo-index hook (pilot, n=4) | -57 to -60% (cost -20%, CI -44%..+4%, not significant) | Fewer calls is the real lever |
| Gate defects found on real traffic | `.env` glued to the previous word (fixed, unreleased); "I want" removed from an instruction | Rewriting text the user did not write is risky |
| Index in a git worktree | `.git` is a file there, so the indexer falls back to a plain walk and ignores `.gitignore` | Reliability bug in the most common Claude desktop setup |
| Index concurrency | SQLite journal mode `delete`; hook, MCP server and SessionStart refresher all open it | Readers and the writer block each other |
| Refresh cost | ~10 ms with no changes at 59 files, run on **every** query, linear in file count | Will not hold on large repos |
| Symlinks in the index | A committed `innocent.py -> /any/file` was indexed and its code served; `notes.md -> .env` passed the secret check (it checks the link's name) | Security bug in 0.6.0; fixed in M0 (see §1.7) |

So v2 reorganises the product around three things that do work: **a cached code index that keeps the agent from re-reading code**, **a meter with budgets**, and **a safety gate that changes nothing unless told to**.

---

# Part 1: High-level design (HLD)

## 1.1 Goals and non-goals

Goals

1. **Cached code intelligence.** After install, the code is parsed once; afterwards only changed content is re-parsed, across sessions, branches and worktrees. A query never waits for a full scan.
2. **Fewer, smaller agent calls.** Deliver the right code slice before the agent goes exploring (hook + MCP), measured by exploration calls and cost.
3. **Spend vs budget.** Show what a feature has cost and will cost against a budget the user sets, from provider-reported usage.
4. **Reliability.** Never block or break the agent: every surface fails open, has a latency budget, and survives concurrent use and crashes.
5. **Zero runtime dependencies, zero LLM, deterministic.** Unchanged hard rules.

Non-goals

- Compressing the system prompt, tool results or the cached prefix (breaks provider caching, unsafe, measured ~0 value).
- Training or running a language model (violates the zero-LLM rule; the cost is not where a model could help).
- Claiming savings that were not measured.

## 1.2 System context

```mermaid
flowchart LR
    dev([Developer])
    subgraph Machine["Developer machine"]
        CC["Claude Code\n(CLI / VS Code)"]
        HOOK["Prompt hook"]
        MCP["MCP server"]
        PROXY["Meter proxy\n(optional)"]
        CORE["ContextGate core\n(library)"]
        CACHE[("Code cache\n~/.cache/contextgate")]
        LEDGER[("Ledger + budgets\n~/.contextgate")]
        REPO[("Repository\n(git)")]
    end
    API[(Anthropic / OpenAI API)]
    dev --> CC
    CC -- "prompt" --> HOOK --> CORE
    CC -- "tool calls" --> MCP --> CORE
    CC -- "HTTPS requests" --> PROXY --> API
    PROXY --> LEDGER
    CORE --> CACHE
    CORE -- "reads, never writes" --> REPO
    dev -- "smarty budget / stats" --> LEDGER
```

## 1.3 Components

| # | Component | Responsibility | Status vs today |
|---|---|---|---|
| C1 | **Code cache** | Detect changes cheaply, parse only new content, store symbols/imports/calls keyed by content hash, shared across worktrees | Rework of `repo_indexer` storage and refresh |
| C2 | **Context service** | Rank symbols for a query, build token-budgeted capsules, verify spans on read, serve hook and MCP | Mostly today's `search`/`build_capsule`, new cache layers and latency budgets |
| C3 | **Meter** | Proxy that forwards requests untouched by default, records provider usage, cache reads/writes, latency | Today's `gateway` with the gate off by default |
| C4 | **Budget** | Feature tagging, price tables, spend vs budget, pre-send estimates, alerts | New |
| C5 | **Safety gate** | Optional deterministic edits of the user's own typed text only; protected spans; verification | Today's `gate`, narrowed |
| C6 | **Optimizer** | The 9-step XML prompt compiler for apps that build prompts themselves | Today's `pipeline`, unchanged, library-only |
| C7 | **Surfaces** | CLI, hook, MCP server, proxy, statusline, library API, VS Code extension (paused) | Statusline is new |
| C8 | **Evaluation harness** | Reproducible A/B runs that produce every savings number the product shows | New; required before any savings claim |

## 1.4 Key flows

**Install (one time per machine, once per repo)**

```mermaid
sequenceDiagram
    participant U as User
    participant CLI as smarty init
    participant C1 as Code cache
    U->>CLI: pip install contextgate-core; smarty init
    CLI->>CLI: register hook, MCP, statusline (settings.local.json)
    CLI->>C1: index --background
    C1->>C1: list files via git (works in worktrees), hash, parse only blobs not in the shared cache
    C1-->>CLI: generation 1 ready
```

**Prompt (every user turn): must finish inside the hook budget**

```mermaid
sequenceDiagram
    participant CC as Claude Code
    participant H as Hook
    participant C2 as Context service
    participant C1 as Code cache
    CC->>H: UserPromptSubmit {prompt, session}
    H->>C1: quick_refresh(budget 120 ms)
    C1-->>H: generation N (fresh or "stale, refresh queued")
    H->>C2: capsule(prompt, generation N, budget)
    C2->>C2: capsule cache hit? else rank, slice, verify hashes on read
    C2-->>H: capsule or nothing (below confidence)
    H-->>CC: additionalContext (or empty)
```

**Request through the meter (optional)**

```mermaid
sequenceDiagram
    participant CC as Claude Code
    participant P as Meter proxy
    participant API as Provider
    participant L as Ledger/Budget
    CC->>P: POST /v1/messages (feature tag from header/env/branch)
    P->>L: pre-send estimate vs remaining budget (warn only)
    P->>API: forward bytes unchanged (gate off by default)
    API-->>P: stream response + usage
    P-->>CC: relay as it arrives
    P->>L: record usage, cache read/write, cost (after response)
```

## 1.5 Caching strategy (the "check code in a cached manner" requirement)

Four layers, each cheaper than the one below and each keyed so it can never return stale data.

| Layer | Key | Answers | Cost on a hit |
|---|---|---|---|
| L0 Git index | git blob id from `git ls-files -s` | "Which content does this tracked, unmodified file have?" without reading it | One `git` call per refresh, no file reads |
| L1 Stat fingerprint | (path, mtime_ns, size, inode) | "Did this untracked or modified file change since last time?" | One `stat` |
| L2 Shared parse cache | blob id + parser version | "Symbols, imports, calls for this content" (shared by every worktree and branch on the machine) | One indexed SQLite read, no parsing |
| L3 Query cache | (normalised query, generation, budget) | "The capsule for this prompt" | One read |

Rules

- The **blob id** is git's own content hash (`sha1("blob " + len + "\0" + bytes)`), computed by git for tracked files and by us for anything else, so tracked, untracked and dirty files share one key space.
- A **generation** counter increments whenever any file's blob id changes; L3 entries for older generations are dead.
- **Spans are verified on read.** Immediately before a slice is returned, its file's current blob id must equal the indexed one; a mismatch is a cache miss (re-parse that file), never an error. A file can still change after verification and before the agent reads the capsule; that residual race is bounded to the time between return and use, and every verification miss is counted (§2.13). The full rules are in §2.4.
- **Provider prompt cache is preserved:** nothing in the cached prefix is ever modified; capsules are added only to the uncached user turn, are deterministic for the same input, and are deduplicated per session.

## 1.6 Reliability design

| Concern | Design |
|---|---|
| Never break the agent | Every surface fails open: an exception means "no capsule" / "forward the original bytes" |
| Latency | Hard budgets: hook total 300 ms p95 (refresh share 120 ms), MCP tool 1 s, proxy overhead 50 ms p95 |
| Large repos | Refresh is incremental and time-boxed; leftover work is finished by a background refresher; queries serve the last complete generation |
| Concurrency | SQLite WAL + `busy_timeout`; exactly one writer per database through an OS file lock; readers never wait for the writer |
| Crashes | Each refresh batch is one transaction; a crash leaves the previous generation intact |
| Upgrades | Versioned schema with migrations; parser version in the cache key, so a parser fix re-parses only affected languages |
| Worktrees | Repository detection through `git rev-parse`, never `isdir(.git)` |
| Partial refresh | A capsule never silently omits unparsed files: it is labelled partial and names what it excluded (§2.7) |
| Repeated slowness or errors | Circuit breaker: after 3 consecutive refresh deadline misses or errors in 10 minutes, the hook stops refreshing and serves the last generation (or the cheaper repo map) for 10 minutes |
| Parser failure | Per file: a parser exception quarantines that blob (recorded with the parser version) and indexing continues; other files and languages are unaffected |
| Corrupt, full or unreadable cache | The cache is derived data: fail open (no capsule), rename the broken database aside, rebuild in the background; `smarty doctor` reports it |
| Observability | `smarty doctor` reports freshness, generation, cache hit rates, p95 latencies, verification misses, quarantined files, last errors |

## 1.7 Security and privacy: threat model

| Asset or entry point | Threat | Control |
|---|---|---|
| Repository files | Committed symlink serves a file from outside the repo, or a secret under an innocent name | **Never index or read any path that passes through a symlink**, check containment on the resolved path, apply the secret filter to the resolved path (fixed in M0) |
| Repository files | Secrets in fixtures, notebooks, generated files | Index only what git lists (respects `.gitignore`), deny-by-default sensitive patterns, user-configurable `exclude` globs, redaction of returned slices, redaction tests |
| Repository files | ContextGate modifies the repo | It never writes inside a repo; state lives under `~/.cache/contextgate` and `~/.contextgate` |
| MCP server | Another local process queries source code | The server speaks only over stdin/stdout to the Claude Code process that spawned it; it opens no port. It serves only the workspace it was registered for by `smarty init` |
| Hook | Malicious prompt makes the hook read arbitrary paths | The hook only ranks indexed symbols; reads go through the same containment check |
| Proxy | Credential exposure | Credentials forwarded untouched; headers, cookies and bodies never logged (tested); loopback bind unless `--allow-remote` |
| Proxy | Another local user or process uses it | It forwards that client's own credentials, so it grants nothing new on a single-user machine. A per-install token is deferred to multi-user support (Appendix A) |
| Ledger | Leaks prompts | Counts and costs only; request-body recording is opt-in, owner-only (0600) |
| Releases | Supply chain | Zero runtime dependencies; PyPI trusted publishing; workflow actions pinned to commit SHAs |

## 1.8 Keep, change, drop

| Area | Decision |
|---|---|
| Repo indexer parsing, ranking, capsule, MCP tools | **Keep**, behind the new cache |
| Per-repo `.smarty/index.db` | **Change** to a shared content-addressed cache + small per-worktree state |
| Refresh on every query | **Change** to time-boxed quick refresh + background refresher |
| Gateway | **Change**: meter first; gate off by default (`--gate off|safe|aggressive`) |
| Gate on tool descriptions | **Drop** (rewrites text the user did not write; measured ~0 value) |
| `strict` profile name | **Rename** to `safe`, user typed text only |
| Optimizer (`optimize()`) | **Keep**, library only; not used on agent traffic |
| VS Code extension | **Paused**, unchanged |

---

# Part 2: Low-level design (LLD)

## 2.1 Package layout

```
contextgate_core/
  __init__.py            public API (lazy), unchanged surface + new budget API
  config.py              NEW  layered config: defaults < ~/.contextgate/config.json < <repo>/.contextgate.json < env
  util/
    locks.py             NEW  cross-process writer lock (fcntl / msvcrt), timeouts
    sqlite.py            NEW  connect(): WAL, busy_timeout, foreign keys, migrations runner
    gitio.py             NEW  rev-parse, ls-files -s -z, status --porcelain=v2 -z, blob id
    timebox.py           NEW  deadline helper used by every latency-budgeted path
  codecache/             replaces repo_indexer storage + refresh
    detect.py            change detection (L0/L1)
    parsers/__init__.py  parser registry {lang: (parse_fn, version)}
    parsers/python.py, typescript.py, markdown.py   (moved from repo_indexer, unchanged logic)
    store.py             shared parse cache (L2) + per-worktree view
    refresher.py         quick_refresh(deadline), full_refresh(), background loop
  context/
    rank.py              search(): FTS5 BM25 + graph/recency boosts (moved)
    capsule.py           build_capsule(), find_references(), repo_map(), get_slice() + verify-on-read
    qcache.py            L3 query cache
  meter/
    proxy.py             today's gateway.py, gate optional
    ledger.py            schema v2: + feature, session, cost columns
    pricing.py           price tables (user supplied + shipped defaults with a date)
    budget.py            NEW  budgets, spend, forecasts, alerts
  gate/                  today's gate.py split: spans.py, rules.py, requests.py
  optimizer/             today's pipeline.py, data_contracts.py, registry.py (unchanged)
  surfaces/
    cli.py, hook.py, mcp_server.py, statusline.py (NEW), bridge.py
```

Root launchers stay (existing `smarty init` registrations depend on them).

## 2.2 Storage

### Shared code cache: `~/.cache/contextgate/code.db` (one per machine)

```sql
CREATE TABLE blobs(            -- one row per distinct file content ever parsed
  blob_id   TEXT NOT NULL,     -- git blob sha1
  lang      TEXT NOT NULL,
  parser_v  INTEGER NOT NULL,  -- bump a parser -> only its language re-parses
  tokens    INTEGER, imports TEXT,
  last_used REAL,              -- for LRU eviction
  PRIMARY KEY(blob_id, lang, parser_v));
CREATE TABLE symbols(
  id INTEGER PRIMARY KEY, blob_id TEXT, lang TEXT, parser_v INTEGER,
  name TEXT, kind TEXT, start INTEGER, end INTEGER, sig TEXT, doc TEXT, calls TEXT);
CREATE INDEX symbols_blob ON symbols(blob_id, lang, parser_v);
```

### Per-worktree view: `~/.cache/contextgate/repos/<worktree-id>.db`

`worktree-id` = sha1 of the absolute worktree path (stable, no files inside the repo).

```sql
CREATE TABLE meta(k TEXT PRIMARY KEY, v TEXT);         -- schema, generation, last_full_refresh, root
CREATE TABLE files(
  path TEXT PRIMARY KEY, blob_id TEXT, lang TEXT,
  mtime_ns INTEGER, size INTEGER, ino INTEGER,          -- L1 fingerprint (only for untracked/dirty files)
  tracked INTEGER, generation INTEGER);
CREATE VIRTUAL TABLE fts USING fts5(name, sig, doc, path, calls, symbol_id UNINDEXED);
CREATE TABLE qcache(key TEXT PRIMARY KEY, generation INTEGER, capsule TEXT, created REAL);   -- L3
```

The FTS table lives per worktree (ranking needs paths); building it from cached symbols is a copy, not a parse.

### Ledger: `~/.contextgate/ledger.db` (schema v2, migrated from v1)

```sql
-- added to requests(...)
feature TEXT, session TEXT, repo TEXT,
cost_usd REAL,                     -- from provider usage x price table at write time
price_table TEXT                   -- id/date of the price table used
CREATE TABLE budgets(feature TEXT PRIMARY KEY, usd REAL, tokens INTEGER, period TEXT, created REAL);
```

All databases: `PRAGMA journal_mode=WAL; PRAGMA busy_timeout=2000; PRAGMA synchronous=NORMAL`.

## 2.3 Change detection (`codecache/detect.py`)

```text
detect(root, deadline) -> Changes
  top   = git rev-parse --show-toplevel          # works for worktrees and submodules
  if not top: return walk_mode(root)             # non-git: L1 only, pruned walk, IGNORE_DIRS
  tracked = git ls-files -s -z                   # path -> (mode, blob_id) from the git index: no file reads
  dirty   = git status --porcelain=v2 -z --untracked-files=normal
            # modified + untracked-not-ignored paths; git uses its own stat cache, so this is fast
  for path in tracked - dirty:   blob = tracked[path].blob_id          # L0: trust git
  for path in dirty:
      st = stat(path); row = files[path]
      if row and (st.mtime_ns, st.size, st.ino) == row.fingerprint: blob = row.blob_id   # L1
      else: blob = git_blob_id(read(path))                                               # hash once
  filter: indexable extension, size <= MAX_FILE_BYTES, not secret-looking
  return added/changed/removed vs files table
```

Cost with no changes: two `git` calls, `stat` only on dirty files. Untracked-file fingerprints use L1 so repeated prompts do not re-hash.

Extra rules:

- **Dirty window:** a file whose mtime is within 2 s of the last refresh is hashed even if its fingerprint matches (filesystem timestamp granularity and rapid saves can defeat stat checks; git handles "racily clean" files the same way).
- **Symlinks:** every candidate path goes through `resolve_inside()`; anything reached through a symlink is skipped and, if it was indexed before, removed.
- **Deletions:** a path that disappears is removed from `files`, its FTS rows and the generation's query cache in the same transaction.

## 2.4 Cache-correctness specification

Invariant: **a slice returned to the agent matches the file's content at the moment of return, or nothing is returned.**

Invalidation order, each step only if the previous one cannot decide: git index blob id -> stat fingerprint (outside the dirty window) -> content hash -> parse (L2 lookup or parser) -> slice verification. Any verification failure is a cache miss, never an error.

| Event | Detected by | Effect |
|---|---|---|
| Edit of a tracked file | `git status` lists it dirty | Hash, re-parse on miss, generation +1 |
| Edit within the stat granularity | Dirty-window rule | Hashed regardless of fingerprint |
| New untracked file | `git status --untracked-files=normal` | Indexed |
| Delete, or delete then recreate | Path missing from the listing / new fingerprint | Rows removed in one transaction / re-indexed as new content |
| Rename (including case-only) | Old path gone, new path present | Old rows removed; new path is an L2 hit (same blob), no re-parse |
| Branch switch / checkout | Blob ids change in the git index | Changed files only; unchanged blobs stay L2 hits |
| Symlink added or changed | `resolve_inside()` | Never indexed; previously indexed rows removed |
| Mode or permission change | Not content | No effect (keys are content-based) |
| Parser version bump | Key includes `parser_v` | That language re-parses lazily; generation +1 |
| Config change affecting capsules | Config hash in the L3 key | Old capsules unreachable |
| Edit after verification, before the agent reads the capsule | Not detectable by design | Residual race; bounded by the agent's own read, which sees the current file |


## 2.5 Refresh (`codecache/refresher.py`)

```text
quick_refresh(root, deadline):            # called by hook / MCP before a query
  if not try_writer_lock(timeout=0): return current_generation   # someone else refreshes; serve what exists
  changes = detect(root, deadline)
  for each changed path (most recently modified first) while time_left(deadline):
      ensure_parsed(blob_id, lang)        # L2 lookup; parse only on miss
      upsert files row + FTS rows         # batched, one transaction per 200 files
  if work left: mark "partial", spawn background refresher (detached, single instance via lock)
  if anything committed: generation += 1
  return generation

ensure_parsed(blob_id, lang):
  hit = code.db lookup (blob_id, lang, parser_v); if hit: touch last_used; return
  src = read file (verify its blob_id first); syms, imports = parsers[lang](src)
  insert blobs + symbols (own transaction, writer lock on code.db)
```

Background refresher: same loop with no deadline, exits when done; started at SessionStart and whenever a quick refresh was partial. LRU eviction keeps `code.db` under a configured size (default 500 MB).

## 2.6 Parsers (`codecache/parsers`)

```python
class Parser(Protocol):
    lang: str
    version: int                       # bump on any output change
    def parse(self, src: str) -> tuple[list[Symbol], list[str]]: ...   # symbols, imports
```

Registry maps extensions to parsers. Python (`ast`, regex fallback), TypeScript/JavaScript (masked structural regex), Markdown (sections) move over unchanged. New languages are new modules plus an extension entry; a parser bug fix bumps only its version.

## 2.7 Context service (`context/`)

```text
capsule(root, query, budget, session):
  gen  = quick_refresh(root, deadline=now+120ms)
  key  = sha1(normalise(query), gen, budget, config_hash, parser_versions)   # stored in this worktree's db only
  if qcache[key]: return dedupe_against_session(qcache[key], session)
  hits = rank(query)                     # unchanged ranking: FTS5 BM25 weights, name boost, graph, recency, test penalty
  if confidence(hits) < MIN_CONFIDENCE: return None
  slices = for each hit: verify_on_read(path, blob_id) then get_slice
  capsule = pack(slices, budget)         # deterministic order, stable formatting, one provenance line per slice
  if refresh was partial and a top-ranked file is unparsed: label the capsule "partial" and list excluded files
  qcache[key] = capsule
  return dedupe_against_session(capsule, session)
```

**Capsule quality contract:** at most `capsule_tokens` tokens (default 450), at most 5 symbols and 2 per file, deterministic order (score, then path, then line), returned only if confidence >= `min_confidence`.

**Confidence** (today's implementation, now specified): the top hit's BM25 score normalised by the query's own best possible score, adjusted by the name-match boost, graph and recency multipliers and the test penalty, in [0, 1]; the capsule is suppressed below 0.34. Tuned only with `eval_retrieval.py --golden`, never by hand.

**Provenance:** each slice carries one line, e.g. `why: name match "retry", called by 2 other hits, edited 3h ago`, so a user can audit why it was chosen.

`verify_on_read` compares the file's current blob id (L1 fingerprint first, hash only if it moved) with the indexed one; a mismatch triggers `ensure_parsed` for that file only before slicing.

## 2.8 Concurrency (`util/locks.py`, `util/sqlite.py`)

| Process | Reads | Writes |
|---|---|---|
| Hook (short-lived, per prompt) | worktree db, code db | only under `try_writer_lock(0)` |
| MCP server (long-lived) | same | same |
| Background refresher | same | holds the writer lock while running |
| Proxy | ledger | ledger rows (WAL, after the response) |

One lock file per database (`<db>.lock`, `fcntl.flock` / `msvcrt.locking`). Readers never take it; WAL lets them read the last committed generation while a writer works. The OS releases these locks when the holding process dies, so a killed refresher cannot leave a stale lock; its uncommitted batch rolls back and the previous generation stays valid.

## 2.9 Meter and budget (`meter/`)

Feature attribution, first match wins (the stored key is always the explicit or mapped feature, never a branch name):

1. Request header `X-ContextGate-Feature` (for SDK users).
2. Environment `CONTEXTGATE_FEATURE` in the shell that started the agent.
3. Workspace mapping in config: `{"features": {"/path/to/repo": "login-page"}}`.
4. `unassigned`. The current branch is shown next to it as a hint, so the user can tag it, but it is not used as the key (branches are renamed, reused and unrelated to features).

Budget states, configurable per budget:

| State | When | Default action |
|---|---|---|
| ok | under 80% | none |
| warning | 80-100% | statusline turns amber, `smarty budget` and the proxy log say so |
| limit | 100% reached | statusline red; if `hard_limit: true`, the proxy refuses new requests with a clear 429-style JSON error naming the budget (never edits or truncates a request) |
| paused | user ran `smarty budget pause <feature>` | proxy refuses until resumed |

Hard limits are opt-in: stopping an agent mid-task can lose work, so the user chooses it per budget.

Cost of a request, from provider usage: `fresh*in + cache_write*in*w_cw + cache_read*in*w_cr + output*out`, with prices and cache multipliers from the price table (shipped defaults carry their date; `--prices FILE` overrides).

Pre-send estimate (shown, never blocking): input cost from the calibrated estimator (`estimate x calibration ratio`, already in the ledger) assuming the provider caches the same prefix share as the feature's recent average; output cost from the feature's median output per request. Reported as a range.

```text
smarty budget set login-page --usd 5
smarty budget show [--feature login-page]
  login-page   spent $1.84 of $5.00 (37%)  | 212 requests | cache reads 89% of input
               cost split: cache reads 51% | output 25% | cache writes 23% | fresh 1%
               at the last 7 days' rate: budget lasts ~9 more days
               measured savings: gate $0.00 | context capsules (exploration calls avoided): see `smarty ab`
```

Actual spend comes from provider usage and is exact; only the pre-send estimate is a range. `smarty budget show --json` / `--csv` export the same data for finance review.

Savings are only ever shown from measurement: gate savings from the ledger; capsule savings only from an A/B comparison (`ab_compare`), labelled as an estimate with its confidence interval.

Statusline (`surfaces/statusline.py`): registered by `smarty init` as Claude Code's `statusLine` command; prints one line from the ledger, e.g. `login-page $1.84/$5.00 · cache 89% · ctx ✓`. Reads only, under 50 ms.

## 2.10 Safety gate (`gate/`)

- Proxy default: `--gate off`; the request bytes are forwarded unchanged.
- `safe` (today's `strict`, narrowed): only the user's own typed text blocks; never system prompts, tool definitions, tool results, assistant content or `<system-reminder>` blocks; no change at all if the only difference would be whitespace.
- `aggressive`: same scope plus articles; opt-in, labelled lossy.
- Fixes carried over: dot-names (`.env`) protected; leading "I want" no longer treated as filler inside quoted or example text.

## 2.11 Configuration (`config.py`)

JSON (Python 3.9 has no TOML reader). Layers: built-in defaults < `~/.contextgate/config.json` < `<repo>/.contextgate.json` < environment (`CONTEXTGATE_*`, with the old `SMARTY_*` names still read).

```json
{
  "hook": {"budget_ms": 300, "refresh_ms": 120, "capsule_tokens": 450, "min_confidence": 0.34},
  "cache": {"dir": "~/.cache/contextgate", "max_mb": 500},
  "index": {"exclude": ["fixtures/**", "**/*.ipynb"], "follow_symlinks": false},
  "meter": {"gate": "off", "record": false, "prices": null},
  "budget": {"default_feature": "branch"}
}
```

## 2.12 Public API additions

```python
from contextgate_core import code_cache, context, budget

code_cache.refresh(root, deadline_ms=None) -> RefreshStats      # generation, reparsed, cache_hits, partial
context.capsule(root, query, budget=450) -> str | None
budget.spend(feature=None, since=None) -> Spend                  # usd, tokens, split, requests
budget.estimate(request_body, feature) -> Estimate               # low/high usd
```

Existing names (`gate_text`, `gate_request`, `optimize`, `estimate_tokens`, `audit_agent_response`) stay, pinned by `tests/test_public_api.py`.

## 2.13 Error handling and observability

- Every surface wraps its work in `timebox(deadline)` and a catch-all that logs to `~/.contextgate/logs/<surface>.log` (rotating, counts and error types, no prompt text) and returns the fail-open result.
- Local metrics only (no network): counters and latency histograms per surface in `~/.contextgate/metrics.db`, exportable with `smarty doctor --json`.
- `smarty doctor` adds: repository detection mode (git/worktree/walk), generation and age, partial-refresh flag, L0/L1/L2/L3 hit rates, hook p50/p95 from its log, verification misses, circuit-breaker trips, quarantined files, last 5 errors.

## 2.14 Evaluation harness (C8)

Every savings number the product shows must come from here. Protocol, fixed before results are seen:

| Item | Definition |
|---|---|
| Tasks | A fixed set of at least 10 tasks per repository (locate, explain, fix, refactor, test), on at least 3 repositories of different languages and sizes, including a worktree scenario |
| Arms | A: no ContextGate; B: hook + MCP capsules. Same model, same commit, fresh session per run |
| Randomisation | Arm order randomised per task; at least 3 runs per task per arm |
| Primary metrics | Exploration tool calls before the first edit or answer; weighted cost from provider usage; task success (scripted check per task) |
| Secondary | Wall-clock time, cache-read share, capsule acceptance (agent used a capsule file), stale-slice rate, hook p95 |
| "Exploration call avoided" | A `Read`/`Grep`/`Glob`/search tool call made in A but not needed in B, counted as the per-task difference in exploration calls |
| Sample size | `smarty audit --power` from pilot variance; report the effect with a 95% CI; no claim if the CI includes 0 |
| CI regression gates | No increase in hook p95, zero stale-slice failures, byte-identical proxy forwarding with the gate off, budget math within 0.1% |


## 2.15 Acceptance criteria (each becomes a test or a benchmark in CI)

| Criterion | Target |
|---|---|
| Worktree detection | Index in a `git worktree` matches the main checkout's file list exactly |
| No-change quick refresh | p95 under 30 ms at 2,000 files, under 120 ms at 50,000 files (synthetic repo benchmark) |
| Second worktree of the same repo | 0 re-parses for unchanged blobs (L2 hits = 100%) |
| Parser version bump | Re-parses only that language |
| Concurrency | 4 processes querying while one refreshes: zero "database is locked" errors, readers never wait over 50 ms |
| Crash safety | Kill -9 during refresh, restart: previous generation intact, next refresh completes |
| Stale data | Fuzz: random edits between queries never return a slice whose lines differ from the file at return time |
| Symlinks | No path through a symlink is ever indexed or read (tests in `tests/test_repo_indexer.py`) |
| Partial refresh | A capsule built from a partial generation is always labelled and lists excluded files |
| Parser crash | A file that crashes its parser is quarantined; all other files index normally |
| Hook | p95 under 300 ms end to end, empty output on any error |
| Meter | Byte-for-byte forwarding with `--gate off` (test compares upstream bodies) |
| Budget | Ledger cost matches a hand computation from recorded usage within 0.1% |

## 2.16 Migration and milestones

| Milestone | Content | Ships as |
|---|---|---|
| M0 | 0.6.1 bug fixes: **symlink containment (done)**, `.env` gluing (done), tool descriptions out of `strict`, no whitespace-only edits, `HEAD` support, worktree detection via `git rev-parse`, WAL + busy_timeout on the current index | 0.6.1 (small, safe) |
| M1 | **Done** (see §2.18): `dbutil`, `locks`, `gitio`, `codecache` with L0-L2, migration from `.smarty/index.db`, acceptance tests | 0.7.0 |
| M2 | **Done** (see §2.19): stored import graph and git state (instead of L3), time-boxed hook, background refresher, breaker, `explain`, doctor metrics | 0.7.0 |
| M3 | **Done** (see §2.20): gate off by default, ledger v2, pricing, budgets, status line | 0.8.0 |
| M4 | Config layering, public API additions, docs | 0.8.0 |
| E1 | Evaluation harness (§2.14) and the first full A/B; runs alongside M1-M3 | Required before any savings claim in docs or UI |

Each milestone is releasable alone; M0 does not depend on the rest.

## 2.17 Open questions

1. Default price table: ship dated defaults (convenient, can go stale) or require `--prices` (always correct, more setup)?
2. Feature attribution: is a per-repository mapping plus an explicit tag enough, or do you need per-session tags?
3. Cache location: is `~/.cache/contextgate` acceptable, or should it stay inside each repo for portability?
4. Should the proxy keep the gate at all, or should gating live only in the library?

## 2.18 M1 as built (differences from the plan, and measurements)

| Topic | Planned | Built |
|---|---|---|
| Layout | `util/` and `codecache/` sub-packages | Flat modules (`dbutil.py`, `locks.py`, `gitio.py`, `codecache.py`): the package is deliberately flat |
| Shared cache schema | `blobs` + `symbols` tables | One `parsed(blob_id, lang, parser_v, payload JSON)` table; the per-worktree index keeps the 0.6 tables, so ranking code is unchanged |
| Change detection | `git status` | `ls-files -s`, `diff-files` and `ls-files --others`, run in parallel (process start-up dominated) |
| Cache safety | keyed by git blob id | Keyed by the blob id of the bytes actually parsed, so an edit racing a refresh, or a filter, cannot poison other worktrees |
| In-repo state | none | `.smarty/` still holds hook session files and `init` backups; the index moved out |
| Query during a long refresh | time-boxed | Waits 2 s, then answers from the current index; capsules verify every quoted file. The time-boxed hook and background refresher are M2 |

Measured on synthetic Python repos (macOS, Apple Silicon), against 0.6.1:

| | 2,000 files | 20,000 files | 50,000 files |
|---|---|---|---|
| No-change refresh, p95 | 19 ms (0.6.1: 86 ms) | 80 ms (0.6.1: 720 ms) | 184 ms |
| First index | 0.47 s (0.6.1: 0.40 s) | 4.2 s (0.6.1: 3.3 s) | 14.2 s |
| Second worktree (0 parses) | 0.24 s | 2.3 s | 5.5 s |

Against §2.15: the 30 ms target at 2,000 files is met; the **120 ms target at 50,000 files is missed** (184 ms: git's own listing and 50,000 index rows). Candidates for M2: read fewer columns, git `fsmonitor`/untracked cache when enabled. Retrieval on the golden set is identical to 0.6.1 (recall@5 0.944, top-1 0.833).

## 2.19 M2 as built (differences from the plan, and measurements)

| Topic | Planned | Built |
|---|---|---|
| L3 query cache | Capsule cached per (query, generation, budget) | **Not built.** Profiling showed ranking spent its time on work repeated for every query: rebuilding the import graph (~34 ms at 20k files) and a second `git status` (~31 ms). Both are now stored, which speeds up every query; an exact-query cache would rarely hit |
| Provenance | A `why:` line per slice inside the capsule | In `smarty explain` and the search result only: in the capsule it would cost tokens on every prompt and the user never sees it |
| Partial capsule | Label and list excluded files | Label with the count; listing files costs tokens |
| Cold start | Time-boxed refresh | A repo with no index and more than 500 files is indexed only in the background (inline it took up to 2 s) |
| Hard stop | Latency budgets | Plus a 2 s `SIGALRM` cutoff in the hook (POSIX) |
| Metrics | `metrics.db` per surface | `hook.log` (timings and outcomes only), summarised by `smarty doctor` |
| MCP budget (1 s) | Time-boxed | Unchanged: explicit tool calls refresh fully (2 s lock wait), accuracy matters more there |

Hook end to end (new process, stdin to output), synthetic Python repos, macOS:

| | 2,000 files | 20,000 files | 50,000 files |
|---|---|---|---|
| Warm p95 | 115 ms (0.6.1: 173) | 227 ms (0.6.1: 862) | **429 ms: misses the 300 ms target** |
| First prompt, unindexed | 70 ms, silent | 87 ms, silent | 115 ms, silent |
| Just-edited symbol found on the next prompt | yes | yes | yes |

**Concurrency defect found by CI in M1, fixed here:** several processes opening a brand-new index at once could get `database is locked` (switching a database to WAL ignores `busy_timeout`). Opening now retries that step and no longer writes to an existing index. Reproduced locally at 25 failures in 2,400 opens; 0 after the fix.

0.6.1 returned context on that very first prompt by indexing while you waited (0.4 s at 2k files, 3.7 s at 20k). Retrieval on the golden set is unchanged.

## 2.20 M3 as built (differences from the plan)

| Topic | Planned | Built |
|---|---|---|
| Where spend comes from | The proxy only | **Claude Code's status line first** (it receives the session cost Claude Code computes): no proxy, no keys, nothing in the request path. The proxy remains for SDK traffic and is the only place a limit can block |
| Feature attribution | header, `$CONTEXTGATE_FEATURE`, workspace mapping | The proxy cannot see the client's environment, so it takes a header, a `/f/<name>` base-URL prefix, `--feature`, or the repository mapping (read from the working directory the agent states in the request). The env variable applies to the status line |
| Hard limit response | 429-style | **400** `invalid_request_error`: clients retry 429s, and a spent budget does not return by retrying |
| Pre-send estimate | A range per request | Not built: a request is mostly history and cached context the client assembles; `budget show` gives the median cost of recent proxied requests instead |
| Prices | `pricing` with multipliers | Per-model table dated 2026-12-07 from the official pricing page (reads are 0.05x or 0.025x on newer models, not 0.1x); 1-hour cache writes priced separately; Haiku 5.5 long-prompt tier; unknown models unpriced |
| Forecast | "lasts N days" | Only with at least 2 days of history |
| Status line registration | Part of `init` | Opt-in `init --statusline`; never replaces an existing status line |
| Not modelled | | Fast mode, US-only inference, batch discounts, server-tool fees, subscription billing |

Verified: cost math against the worked example on the pricing page; an installed wheel registers the status line, records a session and reports it. Verified on a live terminal Claude Code session (2026-12-07): the status line ran and the session's cost was recorded against the mapped feature. Not verified: the desktop app, which the status line documentation does not mention.

---

## Appendix A: review feedback disposition (2026-12-05)

| Feedback | Decision | Where / why |
|---|---|---|
| "Stale output impossible" overstated | Accepted | §1.5 reworded; residual race in §2.4 |
| Invalidation cases (renames, case-only, symlinks, perms, delete/recreate) | Accepted | §2.4 table; symlink bug found and fixed in M0 |
| Partial-refresh semantics | Accepted | Labelled partial capsules, §2.7 |
| L3 key completeness | Partly accepted | Config hash and parser versions added; repo/worktree/branch already isolated (L3 lives in each worktree's own db and branch switches change the generation) |
| Dirty window for mtime | Accepted | §2.3 |
| Deletion in one transaction | Already in design | Made explicit in §2.3 |
| Parser isolation, corrupt-cache handling, circuit breaker | Accepted | §1.6 |
| Capsule quality contract, confidence definition, provenance | Accepted | §2.7 |
| Secret handling: deny-by-default, excludes, gitignore | Accepted | §1.7, §2.11 |
| Budget states and opt-in hard limit | Accepted | §2.9 |
| Stable attribution (not branch) | Accepted | §2.9 |
| Evaluation harness before claims | Accepted, highest priority | §2.14, milestone E1 |
| Local metrics and export | Accepted (local only) | §2.13 |
| MCP authentication / origin restriction | Rejected | The MCP server has no network port; it talks only to the process that spawned it over stdio |
| Stale locks from a killed refresher | Rejected | `flock` locks are released by the OS when the process dies |
| Confidence intervals on actual spend | Rejected | Actual spend uses exact provider counts; estimates are already ranges |
| Six new first-class services | Deferred | Folded into `config`, `doctor` and cache rebuild; only the evaluation harness is a separate module |
| Proxy per-install token, encrypted recordings, hashed ledger paths | Deferred | Relevant for multi-user machines; today loopback-only, opt-in recording at 0600, local ledger |
| File watcher, per-repo eviction quotas, `smarty cache verify` | Deferred | Polling through git is cheap; rebuild covers repair |
| Intent-specific capsules, `/contextgate pin`/`ignore`, budget rollover, currency, team budgets | Deferred | Until the evaluation harness shows a need; JSON/CSV export is included |

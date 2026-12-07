"""M2: the prompt path stays fast and fails open (docs/ARCHITECTURE.md)."""
import json
import os
import subprocess
import sys
import time

import pytest

from contextgate_core import cli, codecache, hook, locks
from contextgate_core import repo_indexer as ri

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@pytest.fixture
def repo(tmp_path):
    r = tmp_path / "repo"
    r.mkdir()
    subprocess.run(["git", "init", "-q", str(r)], check=True)
    (r / "store.py").write_text("def save_order(order):\n    return order\n")
    (r / "api.py").write_text("from store import save_order\n\n\ndef create_order(payload):\n    return save_order(payload)\n")
    return r


def many(root, n=40):
    for i in range(n):
        (root / f"mod{i}.py").write_text(f"def handler_{i}(event):\n    return event\n")


def meta(root, key):
    con = ri._connect(str(root))
    try:
        return ri.get_meta(con, key)
    finally:
        con.close()


def test_a_time_boxed_refresh_still_indexes_the_newest_files(repo):
    many(repo)
    time.sleep(0.02)
    (repo / "just_edited.py").write_text("def fresh_work():\n    pass\n")
    st = ri.refresh(str(repo), deadline_ms=0, min_files=5)
    assert st["reparsed"] == 5 and st["partial"] == 38
    con = ri._connect(str(repo))
    assert con.execute("SELECT COUNT(*) FROM symbols WHERE name='fresh_work'").fetchone()[0] == 1


def test_queries_do_not_ask_git_twice(repo, monkeypatch):
    monkeypatch.setattr(ri, "modified_files", lambda *a: pytest.fail("ran a second git status"))
    hits = ri.search(str(repo), "save order")["hits"]
    assert hits and all(h["modified"] for h in hits)  # untracked files count as uncommitted work


def test_staged_changes_still_count_as_recent(repo):
    subprocess.run(["git", "-C", str(repo), "add", "-A"], check=True)
    assert all(h["modified"] for h in ri.search(str(repo), "save order")["hits"])
    subprocess.run(["git", "-C", str(repo), "-c", "user.email=t@t", "-c", "user.name=t", "commit", "-qm", "i"], check=True)
    assert not any(h["modified"] for h in ri.search(str(repo), "save order")["hits"])


def test_the_import_graph_is_rebuilt_only_when_imports_change(repo, monkeypatch):
    calls = []
    real = ri._resolve_deps
    monkeypatch.setattr(ri, "_resolve_deps", lambda con: calls.append(1) or real(con))
    ri.search(str(repo), "save order")
    ri.search(str(repo), "create order")
    assert len(calls) == 1
    (repo / "store.py").write_text("def save_order(order):\n    return dict(order)\n")  # body edit, same imports
    ri.search(str(repo), "save order")
    assert len(calls) == 1
    (repo / "store.py").write_text("import api\n\ndef save_order(order):\n    return order\n")
    ri.search(str(repo), "save order")
    assert len(calls) == 2


def test_stored_graph_matches_a_freshly_computed_one(repo):
    ri.search(str(repo), "save order")
    con = ri._connect(str(repo))
    deps, indeg = ri._resolve_deps(con)
    got_deps, got_indeg = ri._graph(con, {"api.py", "store.py"})
    assert got_deps == {k: v for k, v in deps.items() if v} and got_indeg == indeg == {"store.py": 1}


def test_a_capsule_from_a_partial_index_says_so(repo):
    ri.refresh(str(repo))
    many(repo)  # newer files than the one asked about; only 10 of them fit
    out = ri.build_capsule(str(repo), "save_order", refresh_ms=0)
    assert out["pending"] > 0 and f'partial="{out["pending"]} files not indexed yet"' in out["capsule"]
    assert "partial=" not in ri.build_capsule(str(repo), "save_order")["capsule"]


def test_background_refresh_finishes_a_partial_index(repo):
    many(repo)
    ri.refresh(str(repo), deadline_ms=0)
    assert int(meta(repo, "partial")) > 0
    assert ri.spawn_background_refresh(str(repo))
    end = time.time() + 30
    while time.time() < end and meta(repo, "partial") != "0":
        time.sleep(0.1)
    assert meta(repo, "partial") == "0"


def test_no_second_background_refresh_while_one_runs(repo):
    holder = locks.FileLock(codecache.index_path(str(repo)) + ".lock")
    assert holder.acquire()
    try:
        assert not ri.spawn_background_refresh(str(repo))
    finally:
        holder.release()


def test_three_slow_refreshes_trip_the_breaker_and_a_fast_one_resets(repo):
    root, slow, fast = str(repo), {"ms": 900, "partial": 0}, {"ms": 10, "partial": 0}
    hook.record_refresh(root, slow)
    hook.record_refresh(root, slow)
    hook.record_refresh(root, fast)
    hook.record_refresh(root, slow)
    hook.record_refresh(root, slow)
    assert not hook.breaker_open(root)
    hook.record_refresh(root, slow)
    assert hook.breaker_open(root)


def test_with_the_breaker_open_the_hook_answers_without_refreshing_and_indexes_in_the_background(repo, monkeypatch):
    root = str(repo)
    ri.refresh(root)
    for _ in range(3):
        hook.record_refresh(root, {"ms": 900})
    spawned = []
    monkeypatch.setattr(ri, "refresh", lambda *a, **k: pytest.fail("refreshed inline while the breaker was open"))
    monkeypatch.setattr(ri, "spawn_background_refresh", lambda r: spawned.append(r) or True)
    monkeypatch.setenv("CLAUDE_PROJECT_DIR", root)
    out = hook.process({"session_id": "b", "prompt": "where is save_order defined", "cwd": root})
    assert "save_order" in out["hookSpecificOutput"]["additionalContext"] and spawned == [root]


def test_the_hook_releases_the_prompt_when_something_hangs(repo):
    code = ("import sys,time; sys.path.insert(0, %r); from contextgate_core import hook; hook.HARD_TIMEOUT_S = 0.3; "
            "hook.process = lambda e: time.sleep(30); sys.exit(hook.main())") % ROOT
    t = time.monotonic()
    p = subprocess.run([sys.executable, "-c", code], input="{}", capture_output=True, text=True, timeout=20)
    if os.name == "posix":
        assert p.returncode == 0 and p.stdout == "" and time.monotonic() - t < 5
        assert '"reason": "timeout"' in open(os.path.join(codecache.cache_dir(), "hook.log")).read()


def test_the_hook_log_never_contains_the_prompt_or_file_names(repo, monkeypatch):
    monkeypatch.setenv("CLAUDE_PROJECT_DIR", str(repo))
    hook.process({"session_id": "p", "prompt": "where is save_order SECRETWORD defined", "cwd": str(repo)})
    log = open(os.path.join(codecache.cache_dir(), "hook.log")).read()
    entry = json.loads(log.splitlines()[-1])
    assert "SECRETWORD" not in log and "store.py" not in log and entry["reason"] and entry["ms"] >= 0


def test_explain_says_why_each_symbol_ranked(repo, capsys):
    assert cli.main(["explain", "--root", str(repo), "save order"]) == 0
    out = capsys.readouterr().out
    assert "store.py:L1-2" in out and "why: name matches save, order" in out and "confidence" in out


def test_the_first_prompt_on_a_large_unindexed_repo_does_not_index_inline(repo, monkeypatch):
    monkeypatch.setattr(hook, "COLD_INLINE_MAX_FILES", 5)
    many(repo)
    spawned = []
    monkeypatch.setattr(ri, "refresh", lambda *a, **k: pytest.fail("indexed a large repo inside the hook"))
    monkeypatch.setattr(ri, "spawn_background_refresh", lambda r: spawned.append(r) or True)
    monkeypatch.setenv("CLAUDE_PROJECT_DIR", str(repo))
    assert hook.process({"session_id": "c", "prompt": "where is save_order defined", "cwd": str(repo)}) is None
    assert spawned == [str(repo)]
    assert '"reason": "indexing"' in open(os.path.join(codecache.cache_dir(), "hook.log")).read()


def test_a_small_unindexed_repo_still_gets_context_on_the_first_prompt(repo, monkeypatch):
    monkeypatch.setenv("CLAUDE_PROJECT_DIR", str(repo))
    out = hook.process({"session_id": "d", "prompt": "where is save_order defined", "cwd": str(repo)})
    assert "save_order" in out["hookSpecificOutput"]["additionalContext"]


def test_a_locked_index_during_bookkeeping_does_not_lose_the_capsule(repo, monkeypatch):
    import sqlite3

    def boom(*a):
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(hook, "record_refresh", boom)
    monkeypatch.setenv("CLAUDE_PROJECT_DIR", str(repo))
    out = hook.process({"session_id": "l", "prompt": "where is save_order defined", "cwd": str(repo)})
    assert "save_order" in out["hookSpecificOutput"]["additionalContext"]


def test_a_terminal_command_run_from_the_chat_gets_no_context(repo, monkeypatch):
    """`!cmd` arrives wrapped in <bash-input>/<bash-stdout>: not a question, so injecting code would only cost tokens."""
    monkeypatch.setenv("CLAUDE_PROJECT_DIR", str(repo))
    ran = ("<bash-input>smarty budget set save_order --usd 5</bash-input><bash-stdout>budget for save_order create_order"
           "</bash-stdout><bash-stderr></bash-stderr>")
    assert hook.process({"session_id": "sh", "prompt": ran, "cwd": str(repo)}) is None
    typed = ran + " where is save_order defined"
    assert "save_order" in hook.process({"session_id": "sh2", "prompt": typed, "cwd": str(repo)})["hookSpecificOutput"]["additionalContext"]

"""Acceptance tests for the cached code index (docs/ARCHITECTURE.md, M1)."""
import os
import signal
import sqlite3
import subprocess
import sys
import textwrap
import time

import pytest

from contextgate_core import codecache, gitio, locks
from contextgate_core import repo_indexer as ri

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def git(repo, *args):
    subprocess.run(["git", "-C", str(repo), "-c", "user.email=t@t", "-c", "user.name=t", *args], check=True, capture_output=True)


@pytest.fixture
def repo(tmp_path):
    r = tmp_path / "repo"
    r.mkdir()
    git(r, "init", "-q")
    (r / "pay.py").write_text("def charge_card(amount):\n    return amount\n")
    (r / "ui.ts").write_text("export function renderCart(items: string[]) {\n  return items.length;\n}\n")
    (r / "notes.md").write_text("# Checkout\n\nHow the cart is charged.\n")
    git(r, "add", "-A")
    git(r, "commit", "-q", "-m", "init")
    return r


def names(root):
    con = ri._connect(str(root))
    try:
        return {r["name"] for r in con.execute("SELECT name FROM symbols")}
    finally:
        con.close()


def test_second_run_parses_nothing_and_unmodified_files_are_not_read(repo, monkeypatch):
    first = ri.refresh(str(repo))
    assert first["parsed"] == 3 and first["reparsed"] == 3
    monkeypatch.setattr(ri, "resolve_inside", lambda *a: pytest.fail("an unchanged tracked file was looked at on disk"))
    again = ri.refresh(str(repo))
    assert again["parsed"] == 0 and again["reparsed"] == 0 and again["unchanged"] == 3


def test_a_second_worktree_parses_nothing(repo, tmp_path):
    ri.refresh(str(repo))
    wt = tmp_path / "wt"
    git(repo, "worktree", "add", "-q", str(wt))
    st = ri.refresh(str(wt))
    assert st["parsed"] == 0 and st["cache_hits"] == 3 and st["reparsed"] == 3
    assert names(wt) == names(repo) and codecache.index_path(str(wt)) != codecache.index_path(str(repo))


def test_edit_add_delete_and_rename(repo):
    ri.refresh(str(repo))
    (repo / "pay.py").write_text("def refund_card(amount):\n    return -amount\n")
    st = ri.refresh(str(repo))
    assert st["parsed"] == 1 and "refund_card" in names(repo) and "charge_card" not in names(repo)
    (repo / "new file ünï.py").write_text("def brand_new():\n    pass\n")  # untracked, spaces and non-ASCII
    assert ri.refresh(str(repo))["parsed"] == 1 and "brand_new" in names(repo)
    os.rename(repo / "ui.ts", repo / "cart.ts")
    st = ri.refresh(str(repo))
    assert st["parsed"] == 0 and st["cache_hits"] == 1 and st["removed"] == 1  # same content: no re-parse
    os.remove(repo / "notes.md")
    assert ri.refresh(str(repo))["removed"] == 1


def test_branch_switch_only_processes_changed_files_and_switching_back_is_free(repo):
    ri.refresh(str(repo))
    git(repo, "checkout", "-q", "-b", "feat")
    (repo / "pay.py").write_text("def charge_wallet():\n    pass\n")
    git(repo, "commit", "-qam", "wallet")
    assert ri.refresh(str(repo))["parsed"] == 1
    git(repo, "checkout", "-q", "-")
    st = ri.refresh(str(repo))
    assert st["parsed"] == 0 and st["cache_hits"] == 1 and "charge_card" in names(repo)


def test_a_parser_version_bump_reparses_only_that_language(repo, monkeypatch):
    ri.refresh(str(repo))
    monkeypatch.setitem(ri.PARSER_VERSIONS, "python", 99)
    st = ri.refresh(str(repo))
    assert st["parsed"] == 1 and st["reparsed"] == 1 and st["unchanged"] == 2


def test_generation_changes_only_when_content_does(repo):
    ri.refresh(str(repo))
    g1 = ri.generation(ri._connect(str(repo)))
    ri.refresh(str(repo))
    os.utime(repo / "pay.py")  # touched, same content
    ri.refresh(str(repo))
    assert ri.generation(ri._connect(str(repo))) == g1
    (repo / "pay.py").write_text("def other():\n    pass\n")
    ri.refresh(str(repo))
    assert ri.generation(ri._connect(str(repo))) == g1 + 1


def test_a_same_size_same_mtime_rewrite_right_after_indexing_is_still_seen(tmp_path):
    (tmp_path / "a.py").write_text("def aaaa():\n    pass\n")
    ri.refresh(str(tmp_path))
    st = os.stat(tmp_path / "a.py")
    with open(tmp_path / "a.py", "r+") as f:  # same inode, same size
        f.write("def bbbb():\n    pass\n")
    os.utime(tmp_path / "a.py", ns=(st.st_atime_ns, st.st_mtime_ns))  # coarse-timestamp filesystem
    ri.refresh(str(tmp_path))
    assert names(tmp_path) == {"bbbb"}


def test_crlf_checkout_still_matches_the_git_blob(repo):
    git(repo, "config", "core.autocrlf", "true")
    os.remove(repo / "pay.py")
    git(repo, "checkout", "--", "pay.py")
    assert b"\r\n" in (repo / "pay.py").read_bytes()
    ri.refresh(str(repo))
    con = ri._connect(str(repo))
    row = con.execute("SELECT * FROM files WHERE path='pay.py'").fetchone()
    assert gitio.matches_blob((repo / "pay.py").read_bytes(), row["sha1"]) and ri.is_current(str(repo), con, "pay.py")


def test_an_edit_racing_the_refresh_cannot_poison_the_shared_cache(repo, monkeypatch):
    """git says the file holds blob X, but it changed before we read it: the parse must not be stored under X."""
    real = gitio.listing
    clean = real(str(repo))[0]
    expected = clean["pay.py"]
    (repo / "pay.py").write_text("def sneaky_edit():\n    pass\n")
    monkeypatch.setattr(gitio, "listing", lambda root: (clean, set(), set()))
    ri.refresh(str(repo))
    cache = codecache.ParseCache()
    assert cache.get(expected, "python", ri.PARSER_VERSIONS["python"]) is None
    assert "sneaky_edit" in names(repo)


def test_a_capsule_never_quotes_a_file_that_changed_since_it_was_indexed(repo, monkeypatch):
    ri.refresh(str(repo))
    assert "return amount" in ri.build_capsule(str(repo), "where is charge_card")["capsule"]  # quoted while current
    (repo / "pay.py").write_text("# moved\n\n\ndef charge_card(amount):\n    return amount * 2\n")
    monkeypatch.setattr(ri, "refresh", lambda *a, **k: {})  # refresh busy or out of time
    out = ri.build_capsule(str(repo), "where is charge_card")
    assert "return amount * 2" not in out["capsule"] and "pay.py:L1" not in out["capsule"]


def test_deadline_gives_a_partial_result_and_the_next_call_finishes(tmp_path):
    for i in range(30):
        (tmp_path / f"m{i}.py").write_text(f"def f{i}():\n    pass\n")
    st = ri.refresh(str(tmp_path), deadline_ms=0)
    assert st["partial"] == 30 and st["reparsed"] == 0
    st = ri.refresh(str(tmp_path))
    assert st["partial"] == 0 and st["reparsed"] == 30


def test_a_time_boxed_refresh_does_not_wait_for_another_one(repo):
    holder = locks.FileLock(codecache.index_path(str(repo)) + ".lock")
    assert holder.acquire()
    try:
        t = time.monotonic()
        assert ri.refresh(str(repo), deadline_ms=100)["locked"] == 1
        assert time.monotonic() - t < 0.5
    finally:
        holder.release()
    assert ri.refresh(str(repo))["parsed"] == 3


@pytest.mark.skipif(os.name == "nt", reason="uses SIGKILL")
def test_a_killed_lock_holder_does_not_leave_the_lock_stuck(tmp_path):
    path = str(tmp_path / "x.lock")
    code = f"import sys,time; sys.path.insert(0,{ROOT!r}); from contextgate_core import locks; l=locks.FileLock({path!r}); l.acquire(); print('held',flush=True); time.sleep(60)"
    p = subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE, text=True)
    try:
        assert p.stdout.readline().strip() == "held"
        assert not locks.FileLock(path).acquire()
        os.kill(p.pid, signal.SIGKILL)
        p.wait()
        assert locks.FileLock(path).acquire(timeout=2)
    finally:
        p.kill()


def test_corrupt_cache_files_are_set_aside_and_rebuilt(repo):
    ri.refresh(str(repo))
    for path in (codecache.index_path(str(repo)), os.path.join(codecache.cache_dir(), "code.db")):
        for suffix in ("-wal", "-shm"):
            if os.path.exists(path + suffix):
                os.remove(path + suffix)
        with open(path, "wb") as f:
            f.write(b"this is not a database" * 200)
    st = ri.refresh(str(repo))
    assert st["parsed"] == 3 and "charge_card" in names(repo)
    assert os.path.exists(codecache.index_path(str(repo)) + ".corrupt")


def test_an_unusable_shared_cache_only_costs_speed(repo):
    os.makedirs(os.path.join(codecache.cache_dir(), "code.db"))  # a directory where the database should be
    assert ri.refresh(str(repo))["parsed"] == 3 and "charge_card" in names(repo)


def test_a_crashing_parser_affects_only_that_file(repo, monkeypatch):
    real = ri.parse_file

    def flaky(lang, src):
        if lang == "ts":
            raise RecursionError("boom")
        return real(lang, src)

    monkeypatch.setattr(ri, "parse_file", flaky)
    assert ri.refresh(str(repo))["reparsed"] == 3 and "charge_card" in names(repo) and "renderCart" not in names(repo)


def test_nothing_but_the_session_folder_is_written_into_the_repository(repo):
    ri.refresh(str(repo))
    ri.build_capsule(str(repo), "charge_card")
    out = subprocess.run(["git", "-C", str(repo), "status", "--porcelain", "--ignored", "--untracked-files=all"],
                         capture_output=True, text=True).stdout.split("\n")
    assert [line for line in out if line] == ["!! .smarty/.gitignore"]


def test_the_old_in_repo_index_is_removed(repo):
    (repo / ".smarty").mkdir()
    (repo / ".smarty" / "index.db").write_bytes(b"old")
    ri.refresh(str(repo))
    assert not (repo / ".smarty" / "index.db").exists()


def test_the_parse_cache_evicts_when_over_its_size(tmp_path):
    cache = codecache.ParseCache(str(tmp_path / "c.db"), max_mb=0)
    for i in range(8):
        cache.put(f"b{i}", "python", 1, {"symbols": []})
    assert cache.evict() == 2 and cache.get("b0", "python", 1) is None and cache.get("b7", "python", 1) is not None


def test_queries_while_other_processes_refresh_never_fail(repo):
    """Several processes (hook, MCP server, session-start refresher) hit the same worktree at once."""
    for i in range(60):
        (repo / f"mod{i}.py").write_text(f"def handler_{i}(event):\n    return event\n")
    code = textwrap.dedent(f"""
        import sys, os; sys.path.insert(0, {ROOT!r})
        from contextgate_core import repo_indexer as ri
        root = {str(repo)!r}
        for n in range(8):
            if int(sys.argv[1]) == 0:
                open(os.path.join(root, "churn.py"), "w").write(f"def churn_{{n}}():\\n    pass\\n")
                ri.refresh(root)
            else:
                assert isinstance(ri.find_symbol(root, "handler_1"), list)
                ri.build_capsule(root, "handler_1 event")
        print("ok")
    """)
    procs = [subprocess.Popen([sys.executable, "-c", code, str(i)], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
             for i in range(5)]
    for p in procs:
        out, err = p.communicate(timeout=120)
        assert p.returncode == 0 and out.strip() == "ok", err[-1500:]


def test_a_query_does_not_hang_behind_a_long_refresh(repo, monkeypatch):
    ri.refresh(str(repo))
    monkeypatch.setattr(ri, "QUERY_LOCK_WAIT", 0.2)
    holder = locks.FileLock(codecache.index_path(str(repo)) + ".lock")
    assert holder.acquire()
    try:
        t = time.monotonic()
        assert ri.find_symbol(str(repo), "charge_card")  # answered from the existing index
        assert time.monotonic() - t < 1.5
    finally:
        holder.release()


def test_many_processes_can_open_a_brand_new_index_at_once(tmp_path):
    """CI on Linux caught "database is locked" here: switching a fresh database to WAL does not honour busy_timeout."""
    import threading

    errors = []
    for trial in range(80):
        root = tmp_path / f"r{trial}"
        root.mkdir()
        gate = threading.Barrier(8)

        def open_index():
            gate.wait()
            try:
                ri._connect(str(root)).close()
            except sqlite3.Error as exc:
                errors.append(str(exc))

        threads = [threading.Thread(target=open_index) for _ in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
    assert errors == []


def test_opening_an_existing_index_does_not_write_to_it(repo):
    ri.refresh(str(repo))
    writer = ri._connect(str(repo))
    writer.execute("BEGIN IMMEDIATE")  # hold the write lock, as a long refresh would
    try:
        t = time.monotonic()
        ri._connect(str(repo)).close()
        assert time.monotonic() - t < 0.5
    finally:
        writer.rollback()


def test_retry_locked_retries_only_lock_errors():
    from contextgate_core import dbutil

    calls = []

    def locked_twice():
        calls.append(1)
        if len(calls) < 3:
            raise sqlite3.OperationalError("database is locked")
        return "done"

    assert dbutil.retry_locked(locked_twice) == "done" and len(calls) == 3
    with pytest.raises(sqlite3.OperationalError):
        dbutil.retry_locked(lambda: (_ for _ in ()).throw(sqlite3.OperationalError("no such table: x")))

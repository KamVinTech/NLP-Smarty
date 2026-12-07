"""M3: spend against a budget, per feature (docs/ARCHITECTURE.md)."""
import http.client
import json
import os
import sqlite3
import subprocess
import sys

import pytest

from contextgate_core import budget, cli, gateway, pricing, statusline
from contextgate_core import ledger as lg
from tests.test_gateway import FakeUpstream, PROMPT, wait_rows  # noqa: F401

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


# ── prices ────────────────────────────────────────────────────────────────────
def test_cost_matches_the_worked_example_on_the_official_pricing_page():
    """Opus 5.5: 10,000 uncached + 40,000 cache-read input and 15,000 output = $0.04 + $0.008 + $0.30."""
    got = pricing.request_cost("claude-opus-5-5", prompt=50_000, output=15_000, cache_read=40_000)
    assert got == pytest.approx(0.348, abs=1e-9)


def test_one_hour_cache_writes_cost_twice_the_input_price():
    five = pricing.request_cost("claude-sonnet-5-5", prompt=1_000_000, output=0, cache_write=1_000_000)
    hour = pricing.request_cost("claude-sonnet-5-5", prompt=1_000_000, output=0, cache_write=1_000_000, cache_write_1h=1_000_000)
    assert (five, hour) == (pytest.approx(2.5), pytest.approx(4.0))


def test_haiku_long_prompts_use_the_higher_tier_and_dated_ids_match():
    assert pricing.request_cost("claude-haiku-5-5", prompt=100_000, output=0) == pytest.approx(0.01)
    assert pricing.request_cost("claude-haiku-5-5", prompt=100_001, output=0) == pytest.approx(0.0500005)
    assert pricing.request_cost("claude-haiku-4-5-20251001", prompt=1_000_000, output=0) == pytest.approx(1.0)


def test_unknown_models_are_unpriced_not_guessed():
    assert pricing.request_cost("some-other-model", 1000, 1000) is None and pricing.request_cost(None, 1, 1) is None


def test_user_prices_override_and_a_broken_file_is_an_error(tmp_path):
    path = tmp_path / "p.json"
    path.write_text(json.dumps({"my-model": {"input": 1, "output": 2, "cache_write_5m": 1, "cache_write_1h": 1, "cache_read": 0}}))
    assert pricing.request_cost("my-model", 1_000_000, 0, prices=pricing.load(str(path))) == pytest.approx(1.0)
    path.write_text(json.dumps({"my-model": {"input": 1}}))
    with pytest.raises(ValueError):
        pricing.load(str(path))


# ── ledger and budgets ────────────────────────────────────────────────────────
@pytest.fixture
def led(tmp_path):
    ledger = lg.Ledger(str(tmp_path / "l.db"))
    yield ledger
    ledger.close()


def test_a_ledger_from_an_older_version_keeps_its_rows(tmp_path):
    path = str(tmp_path / "old.db")
    con = sqlite3.connect(path)
    con.executescript("CREATE TABLE meta(k TEXT PRIMARY KEY, v TEXT); INSERT INTO meta VALUES('schema','1');"
                      "CREATE TABLE requests(id INTEGER PRIMARY KEY, ts REAL, route TEXT, host TEXT, model TEXT, profile TEXT,"
                      " stream INTEGER, applied INTEGER, raw_tokens INTEGER, fwd_tokens INTEGER, up_prompt_tokens INTEGER,"
                      " up_completion_tokens INTEGER, gate_ms REAL, upstream_ms REAL, status INTEGER, fallbacks INTEGER,"
                      " protected_ok INTEGER, error TEXT, audit_score INTEGER, neg_ok INTEGER, entity_ok INTEGER);"
                      "INSERT INTO requests(ts, model, raw_tokens) VALUES(1, 'm', 42);")
    con.commit()
    con.close()
    ledger = lg.Ledger(path)
    assert ledger.rows()[0]["raw_tokens"] == 42 and ledger.rows()[0]["cost_usd"] is None
    ledger.record(feature="f", cost_usd=1.5)
    assert ledger.spent("f") == 1.5
    ledger.close()


def test_a_restarted_session_counter_is_added_not_lost(led):
    for cost in (0.10, 0.50, 0.50, 0.20, 0.30):  # drops from 0.50 to 0.20: the counter restarted
        led.record_session("s1", "login", cost)
    assert led.spent("login") == pytest.approx(0.80)


def test_proxied_sessions_are_not_counted_twice(led):
    led.record(feature="login", cost_usd=1.0)
    led.record_session("s1", "login", 1.0, proxied=True)
    led.record_session("s2", "login", 0.25)
    assert led.spent("login") == pytest.approx(1.25)


def test_a_session_keeps_its_feature_once_it_has_one(led):
    led.record_session("s", "unassigned", 0.1)
    led.record_session("s", "login", 0.2)
    led.record_session("s", "checkout", 0.3)
    assert led.spent("login") == pytest.approx(0.3) and led.spent("checkout") == 0 and led.spent("unassigned") == 0


def test_states_and_what_blocks(led):
    led.set_budget("f", 10)
    row = lambda: led.budgets()["f"]  # noqa: E731
    assert [budget.state(x, row()) for x in (0, 7.9, 8, 10, 12)] == ["ok", "ok", "warning", "limit", "limit"]
    led.record(feature="f", cost_usd=11)
    assert budget.blocks(led, "f") is None  # over budget but soft: warn only
    led.set_budget("f", 10, hard_limit=True)
    assert "used up" in budget.blocks(led, "f")
    led.set_budget("f", 20, hard_limit=True)
    assert budget.blocks(led, "f") is None
    led.pause_budget("f", True)
    assert "paused" in budget.blocks(led, "f") and budget.blocks(led, "other") is None


def test_feature_resolution_order(tmp_path, monkeypatch):
    repo = tmp_path / "work" / "repo"
    (repo / "sub").mkdir(parents=True)
    assert budget.resolve(str(repo)) == "unassigned"
    budget.map_repository(str(tmp_path / "work"), "outer")
    budget.map_repository(str(repo), "inner")
    assert budget.resolve(str(repo / "sub")) == "inner" and budget.resolve(str(tmp_path / "work")) == "outer"
    monkeypatch.setenv("CONTEXTGATE_FEATURE", "from-env")
    assert budget.resolve(str(repo)) == "from-env" and budget.resolve(str(repo), "explicit") == "explicit"
    assert budget.resolve(str(repo), "bad name!") == "from-env"
    assert budget.resolve(str(tmp_path / "workshop")) == "from-env"


# ── status line ───────────────────────────────────────────────────────────────
def session(cost, root="/work/app", sid="abc"):
    return {"session_id": sid, "cwd": root, "workspace": {"project_dir": root}, "model": {"id": "claude-sonnet-5-5"},
            "cost": {"total_cost_usd": cost}}


def test_status_line_records_the_session_and_shows_spend_against_budget(led, monkeypatch):
    monkeypatch.setenv("NO_COLOR", "1")
    monkeypatch.setenv("CONTEXTGATE_FEATURE", "login")
    led.set_budget("login", 5)
    assert statusline.render(session(1.84), led) == "login $1.84 / $5.00 (37%)  session $1.84"
    assert "(37%)" in statusline.render(session(1.84), led)  # same session again: not added twice
    assert "OVER BUDGET" in statusline.render(session(6.0), led)
    assert "no budget set" in statusline.render(session(0.5, sid="z"), _no_budget(led))


def _no_budget(led):
    led.remove_budget("login")
    return led


def test_status_line_does_not_add_a_session_that_goes_through_the_proxy(led, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_BASE_URL", "http://127.0.0.1:8787")
    statusline.render(session(3.0), led)
    assert led.spent("unassigned") == 0


def test_status_line_runs_as_a_process_and_stays_silent_on_garbage():
    run = lambda text: subprocess.run([sys.executable, os.path.join(ROOT, "smarty_statusline.py")], input=text,  # noqa: E731
                                      capture_output=True, text=True, timeout=30)
    ok = run(json.dumps(session(0.5)))
    assert ok.returncode == 0 and "session $0.50" in ok.stdout
    bad = run("not json at all")
    assert bad.returncode == 0 and bad.stdout == "" and bad.stderr == ""


# ── proxy ─────────────────────────────────────────────────────────────────────

@pytest.fixture
def up():
    u = FakeUpstream()
    yield u
    u.stop()


@pytest.fixture
def proxy(tmp_path, up):
    import threading

    started = []

    def make(**kw):
        ledger = lg.Ledger(str(tmp_path / f"p{len(started)}.db"))
        srv = gateway.make_server("127.0.0.1", 0, gateway.Config(f"http://127.0.0.1:{up.port}", ledger=ledger, **kw))
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        started.append((srv, ledger))
        return srv.server_address[1], ledger

    yield make
    for srv, ledger in started:
        srv.shutdown()
        srv.server_close()
        ledger.close()


def send(port, path="/v1/messages", body=None, headers=None):
    raw = json.dumps(body or {"model": "claude-sonnet-5-5", "max_tokens": 5,
                              "messages": [{"role": "user", "content": PROMPT}]}, indent=3).encode()  # odd spacing on purpose
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    c.request("POST", path, body=raw, headers={"Content-Type": "application/json", **(headers or {})})
    r = c.getresponse()
    data = r.read()
    c.close()
    return r, data, raw


def test_by_default_the_proxy_forwards_requests_byte_for_byte(proxy, up):
    port, ledger = proxy()
    r, _, raw = send(port)
    assert r.status == 200 and up.seen[-1]["body"] == raw
    assert wait_rows(ledger)[0]["applied"] == 0


def test_feature_from_header_url_prefix_flag_and_repository(proxy, up, tmp_path):
    port, ledger = proxy()
    send(port, headers={"X-ContextGate-Feature": "from-header"})
    assert "x-contextgate-feature" not in up.seen[-1]["headers"]  # ours, never forwarded
    send(port, path="/f/from-url/v1/messages")
    assert up.seen[-1]["path"] == "/v1/messages"
    budget.map_repository("/work/mapped", "from-repo")
    send(port, body={"model": "claude-sonnet-5-5", "system": "Working directory: /work/mapped/pkg\nBe brief.",
                     "messages": [{"role": "user", "content": "hi"}]})
    send(port)
    assert [r["feature"] for r in wait_rows(ledger, 4)] == ["from-header", "from-url", "from-repo", "unassigned"]
    flagged, led2 = proxy(feature="from-flag")
    send(flagged)
    assert wait_rows(led2)[0]["feature"] == "from-flag"


def test_the_cost_recorded_for_a_request_comes_from_provider_usage(proxy, up, monkeypatch):
    monkeypatch.setattr(gateway, "parse_response", lambda kind, payload: (
        "ok", {"prompt": 50_000, "completion": 15_000, "cache_read": 40_000, "cache_write": 0, "cache_write_1h": 0}))
    port, ledger = proxy(feature="f")
    send(port, body={"model": "claude-opus-5-5", "messages": [{"role": "user", "content": "hi"}]})
    row = wait_rows(ledger)[0]
    assert row["cost_usd"] == pytest.approx(0.348) and row["price_date"] == pricing.PRICES_DATE
    assert ledger.spent("f") == pytest.approx(0.348)


def test_a_used_up_hard_budget_is_refused_clearly_and_never_reaches_the_provider(proxy, up):
    port, ledger = proxy(feature="f")
    ledger.set_budget("f", 1.0, hard_limit=True)
    ledger.record(feature="f", cost_usd=2.0)
    r, data, _ = send(port)
    body = json.loads(data)
    assert r.status == 400 and body["type"] == "error" and body["error"]["type"] == "invalid_request_error"
    assert "smarty budget set f" in body["error"]["message"] and not up.seen
    r, data, _ = send(port, path="/v1/chat/completions")
    assert r.status == 400 and "type" not in json.loads(data)  # OpenAI error shape


def test_a_soft_budget_never_blocks_and_ledger_trouble_never_blocks(proxy, up, monkeypatch):
    port, ledger = proxy(feature="f")
    ledger.set_budget("f", 1.0)
    ledger.record(feature="f", cost_usd=2.0)
    assert send(port)[0].status == 200
    ledger.set_budget("f", 1.0, hard_limit=True)
    monkeypatch.setattr(budget, "blocks", lambda *a: (_ for _ in ()).throw(sqlite3.OperationalError("locked")))
    assert send(port)[0].status == 200


def test_safe_is_an_alias_for_strict_and_bad_modes_are_rejected():
    assert gateway.Config("http://x", profile="safe").profile == "strict" and gateway.Config("http://x").profile == "off"
    for bad in ({"profile": "reckless"}, {"feature": "no spaces allowed"}):
        with pytest.raises(ValueError):
            gateway.Config("http://x", **bad)


# ── command line ──────────────────────────────────────────────────────────────
def test_budget_commands(tmp_path, capsys):
    db = str(tmp_path / "l.db")
    run = lambda *a: cli.main(["budget", *a, "--ledger", db])  # noqa: E731
    assert run("set", "login", "--usd", "5") == 0 and run("set", "login") == 2 and run("set", "bad name", "--usd", "1") == 2
    ledger = lg.Ledger(db)
    ledger.record(feature="login", cost_usd=4.5, ts=None, model="claude-sonnet-5-5", up_prompt_tokens=1000,
                  up_completion_tokens=100)
    ledger.close()
    capsys.readouterr()
    assert run("show") == 0
    out = capsys.readouterr().out
    assert "$4.50 of $5.00 (90%)" in out and "[warning]" in out and "not your bill" in out
    assert run("show", "login", "--json") == 0 and json.loads(capsys.readouterr().out)[0]["remaining_usd"] == 0.5
    assert run("show", "--csv") == 0 and capsys.readouterr().out.startswith("feature,spent_usd,budget_usd")
    assert run("pause", "login") == 0 and run("resume", "login") == 0 and run("remove", "login") == 0
    assert run("pause", "login") == 2


def test_budget_use_maps_the_repository(tmp_path, capsys):
    assert cli.main(["budget", "use", "login", "--root", str(tmp_path)]) == 0
    assert budget.resolve(str(tmp_path)) == "login"


def test_init_statusline_is_opt_in_never_replaces_yours_and_uninstall_removes_it(tmp_path, monkeypatch):
    home = tmp_path / "home"
    repo = tmp_path / "repo"
    home.mkdir()
    repo.mkdir()
    monkeypatch.setenv("HOME", str(home))
    local = repo / ".claude" / "settings.local.json"
    assert cli.main(["init", "--root", str(repo), "--no-index"]) == 0
    assert "statusLine" not in json.loads(local.read_text())
    assert cli.main(["init", "--root", str(repo), "--no-index", "--statusline"]) == 0
    line = json.loads(local.read_text())["statusLine"]
    assert "smarty_statusline.py" in line["command"] and line["refreshInterval"] == 30 and line["type"] == "command"
    assert cli.main(["uninstall", "--root", str(repo)]) == 0 and not local.exists()
    (home / ".claude").mkdir()
    (home / ".claude" / "settings.json").write_text(json.dumps({"statusLine": {"type": "command", "command": "mine.sh"}}))
    assert cli.main(["init", "--root", str(repo), "--no-index", "--statusline"]) == 0
    assert "statusLine" not in json.loads(local.read_text())


def test_stats_says_the_gate_is_off_and_shows_recorded_spend(led):
    led.record(feature="f", cost_usd=0.25)
    text = lg.format_summary(lg.summarize(led.rows()))
    assert "gate: off" in text and "spend at list price: $0.2500" in text and "saved (" not in text


def test_no_forecast_until_there_is_enough_history(led):
    import time

    led.set_budget("f", 10)
    led.record(feature="f", cost_usd=2.0)
    assert budget.report(led, "f")["days_left_at_this_rate"] is None
    led.record(feature="f", cost_usd=2.0, ts=time.time() - 4 * 86400)
    assert budget.report(led, "f")["days_left_at_this_rate"] == pytest.approx(6.0, abs=0.2)  # $4 over 4 days, $6 left


@pytest.mark.parametrize("old", [False, True])
def test_many_processes_can_open_or_upgrade_a_ledger_at_once(tmp_path, old):
    """The proxy and every status line run open it; upgrading an older ledger raced on ALTER TABLE."""
    import threading

    errors = []
    for trial in range(40):
        path = str(tmp_path / f"l{trial}.db")
        if old:
            con = sqlite3.connect(path)
            con.executescript("CREATE TABLE meta(k TEXT PRIMARY KEY, v TEXT); INSERT INTO meta VALUES('schema','1');"
                              "CREATE TABLE requests(id INTEGER PRIMARY KEY, ts REAL, route TEXT, host TEXT, model TEXT, profile TEXT,"
                              " stream INTEGER, applied INTEGER, raw_tokens INTEGER, fwd_tokens INTEGER, up_prompt_tokens INTEGER,"
                              " up_completion_tokens INTEGER, gate_ms REAL, upstream_ms REAL, status INTEGER, fallbacks INTEGER,"
                              " protected_ok INTEGER, error TEXT, audit_score INTEGER, neg_ok INTEGER, entity_ok INTEGER);")
            con.commit()
            con.close()
        gate_ = threading.Barrier(6)

        def opener(i):
            gate_.wait()
            try:
                ledger = lg.Ledger(path)
                ledger.record_session(f"s{i}", "f", 1.0)
                ledger.close()
            except sqlite3.Error as exc:
                errors.append(str(exc))

        threads = [threading.Thread(target=opener, args=(i,)) for i in range(6)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
    assert errors == []


def test_a_session_that_cost_nothing_is_not_counted_as_one(led):
    led.record_session("opened-only", "f", 0.0)
    led.record_session("worked", "f", 0.12)
    assert budget.report(led, "f")["claude_code_sessions"] == 1

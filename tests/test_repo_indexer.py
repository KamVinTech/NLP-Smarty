import json
import os

import pytest

from contextgate_core import codecache, gitio
from contextgate_core import repo_indexer as ri

os.environ.setdefault("SMARTY_LIGHT_TOKENS", "1")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

PY = '''"""mod"""
import os
LIMIT = 5

@decorator
def alpha_beta(x: int, y: str = "a") -> bool:
    """Computes the alpha beta score."""
    return helper(x) and other.call(y)

class Widget(Base):
    size: int
    def render_widget(self, depth):
        return alpha_beta(depth, "z")
'''
TS = '''import { a } from './a';
/** Fetch the user profile */
export async function fetchUser(id: string): Promise<User> {
  return get(`/u/${id}`);
}
export class Store {
  private items = [];
  public addItem(x: number): void {
    if (x) { this.items.push(x); }
  }
}
export interface Opts { a: number; }
export const doIt = async (n: number) => {
  return n;
};
'''
MD = "# Title\nintro text\n## Sub A\nalpha\n```\n# not a heading\n```\n## Sub B\nbeta\n"


@pytest.fixture
def repo(tmp_path):
    (tmp_path / "pkg").mkdir()
    (tmp_path / "pkg" / "mod.py").write_text(PY)
    (tmp_path / "web.ts").write_text(TS)
    (tmp_path / "README.md").write_text(MD)
    (tmp_path / "node_modules").mkdir()
    (tmp_path / "node_modules" / "x.py").write_text("def ignored(): pass\n")
    (tmp_path / ".env").write_text("KEY=1\n")
    (tmp_path / "keys.pem").write_text("x")
    return str(tmp_path)


def _syms(lang, src):
    return {s["name"]: s for s in ri.parse_file(lang, src)[0]}


def test_python_symbols_and_spans():
    s = _syms("python", PY)
    assert {"alpha_beta", "Widget", "Widget.render_widget", "LIMIT"} <= set(s)
    assert s["alpha_beta"]["start"] == 5 and s["alpha_beta"]["end"] == 8  # decorator line included
    assert s["alpha_beta"]["sig"].startswith("def alpha_beta(x: int")
    assert "helper" in s["alpha_beta"]["calls"]
    assert s["Widget"]["sig"].startswith("class Widget(Base) fields: size")
    assert s["Widget.render_widget"]["kind"] == "method"
    assert s["alpha_beta"]["doc"] == "Computes the alpha beta score."


def test_python_syntax_error_falls_back():
    s = _syms("python", "def ok():\n    return 1\n\ndef broken(:\n    pass\n")
    assert "ok" in s


def test_ts_symbols():
    s = _syms("ts", TS)
    assert {"fetchUser", "Store", "Store.addItem", "Opts", "doIt"} <= set(s)
    assert s["fetchUser"]["doc"] == "Fetch the user profile"
    assert (s["Store"]["start"], s["Store"]["end"]) == (6, 11)
    assert "if" not in s


def test_markdown_ignores_fenced_headings():
    s = _syms("markdown", MD)
    assert set(s) == {"Title", "Sub A", "Sub B"}
    assert s["Sub A"]["end"] == 7


def test_discovery_skips_ignored_and_secrets(repo):
    files = set(ri.iter_repo_files(repo))
    assert files == {"pkg/mod.py", "web.ts", "README.md"}


def test_incremental_refresh_and_staleness(repo):
    st = ri.refresh(repo)
    assert st["reparsed"] == 3
    assert ri.refresh(repo)["reparsed"] == 0
    p = os.path.join(repo, "pkg", "mod.py")
    with open(p, "w") as f:
        f.write("\n\n\n" + PY)  # shift all lines by 3
    st = ri.refresh(repo)
    assert st["reparsed"] == 1
    hit = ri.search(repo, "alpha beta score")["hits"][0]
    assert hit["name"] == "alpha_beta" and hit["start"] == 8  # span follows the content, never stale
    os.remove(p)
    assert ri.refresh(repo)["removed"] == 1
    assert not [h for h in ri.search(repo, "alpha beta score")["hits"] if h["path"] == "pkg/mod.py"]


def test_search_identifier_splitting(repo):
    hits = ri.search(repo, "render widget depth")["hits"]
    assert hits[0]["name"] == "Widget.render_widget"
    assert ri.search(repo, "fetch user profile")["hits"][0]["name"] == "fetchUser"


def test_capsule_budget_confidence_and_dedupe(repo):
    out = ri.build_capsule(repo, "fetch user profile", token_budget=200)
    assert out["reason"] == "ok" and out["tokens"] <= 260
    assert "fetchUser" in out["capsule"] and out["capsule"].endswith("</retrieved_context>")
    low = ri.build_capsule(repo, "zzzz qqqq unrelated gibberish")
    assert low["capsule"] == "" and low["reason"] in ("no_match", "low_confidence")
    again = ri.build_capsule(repo, "fetch user profile", exclude=out["delivered"])
    assert ("web.ts", "fetchUser") not in again.get("delivered", [])


def test_slice_path_confinement(repo):
    with pytest.raises(ValueError):
        ri.get_slice(repo, "../etc/passwd", 1, 2)
    with pytest.raises(ValueError):
        ri.get_slice(repo, ".env", 1, 1)
    assert "alpha_beta" in ri.get_slice(repo, "pkg/mod.py", 5, 6)["text"]


def test_redaction_and_tag_escape(repo):
    secret = 'API_KEY = "sk-abcdefghijklmnopqrstuvwxyz123456"\ntoken = "ghp_' + "a" * 36 + '"\n'
    red = ri.redact_secrets(secret)
    assert "sk-abc" not in red and "ghp_aaa" not in red and "[REDACTED]" in red
    assert "</retrieved_context" not in ri._escape_tag("x </retrieved_context> y")


def test_golden_queries_on_this_repo():
    """Regression gate on real project symbols: recall@5 over hand-labelled tasks."""
    ri.refresh(ROOT)
    cases = json.load(open(os.path.join(ROOT, "tests", "golden_queries.json")))
    found = 0
    misses = []
    for c in cases:
        got = {f"{h['path']}:{h['name']}" for h in ri.search(ROOT, c["q"], k=5, recency=False)["hits"]}
        if set(c["expect"]) & got:
            found += 1
        else:
            misses.append(c["q"])
    assert found / len(cases) >= 0.75, f"golden recall@5 {found}/{len(cases)}; misses: {misses}"


SILENT_PROMPTS = [
    "when you say, to activate start a new session in repo, how to do that?",
    "how to do that? where can I start a new session in the repo",
    "thanks that works, what should we do next about the settings",
    "can you explain what you just did in simple words",
    "go ahead and make all the changes first",
]
EMIT_PROMPTS = [
    "fix the tool schema compression to keep optional params",
    "how does the prompt cache simhash lookup work",
    "why does _compress_tool_schema drop defaults",
    "refactor chunk_workspace_file to stream large files",
    "the redact secrets function misses jwt tokens",
]


@pytest.mark.parametrize("prompt", SILENT_PROMPTS)
def test_gate_silent_on_conversation(prompt):
    ri.refresh(ROOT)
    out = ri.build_capsule(ROOT, prompt)
    assert out["capsule"] == "" and out["reason"] == "low_confidence"


@pytest.mark.parametrize("prompt", EMIT_PROMPTS)
def test_gate_emits_on_code_tasks(prompt):
    ri.refresh(ROOT)
    out = ri.build_capsule(ROOT, prompt)
    assert out["reason"] == "ok" and out["capsule"]


def test_gate_ignores_test_files_and_zero_match_noise(repo):
    # a test-file symbol that matches the query must not satisfy the gate on its own
    with open(os.path.join(repo, "test_session_repo.py"), "w") as f:
        f.write("def test_new_session_in_repo():\n    pass\n")
    assert ri.build_capsule(repo, "start a new session in the repo")["reason"] != "ok"
    # exact identifier bypasses the 2-term requirement
    assert ri.build_capsule(repo, "what does render_widget do")["reason"] == "ok"


# ── stemmer, acronyms, graph, docs ───────────────────────────────────────────
def test_stemmer_is_consistent_across_forms():
    assert ri.tokenize("compression") == ri.tokenize("compress")
    assert ri.tokenize("selection") == ri.tokenize("select")
    assert ri.tokenize("class") == ["class"] and ri.tokenize("status") == ["status"]


def _mk(tmp_path, files):
    for name, body in files.items():
        p = tmp_path / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(body)
    return str(tmp_path)


def test_acronym_phrase_matches_symbol_name(tmp_path):
    root = _mk(tmp_path, {"sel.py": "def select_mmr(chunks, k):\n    return chunks[:k]\n"})
    out = ri.build_capsule(root, "maximal marginal relevance selection of chunks")
    assert out["reason"] == "ok" and out["hits"][0]["name"] == "select_mmr"


def test_single_word_abbreviation_aliases_both_ways(tmp_path):
    root = _mk(tmp_path, {"h.py": "def send_msg(req):\n    return req\n"})
    assert ri.search(root, "send message request")["hits"][0]["name"] == "send_msg"
    assert ri.search(root, "send msg req")["hits"][0]["name"] == "send_msg"


def test_acronym_expansion_words_do_not_satisfy_gate(tmp_path):
    # 'mcp' expands to model/context/protocol for retrieval, but 'context' in an unrelated name must not pass the gate
    root = _mk(tmp_path, {"c.py": "def tool_context():\n    return 1\n\ndef get_context():\n    return 2\n"})
    assert ri.build_capsule(root, "mcp handler for tools")["reason"] != "ok"


def test_import_graph_resolution(tmp_path):
    root = _mk(tmp_path, {
        "a.py": "import b\nfrom c import x\n\ndef fa():\n    return b.fb()\n",
        "b.py": "def fb():\n    return 1\n",
        "c.py": "x = 1\n",
        "web/main.ts": "import { u } from './util';\nexport function m() { return u(); }\n",
        "web/util.ts": "export function u() { return 1; }\n",
    })
    con = ri._connect(root)
    ri.refresh(root, con)
    deps, indeg = ri._resolve_deps(con)
    assert deps["a.py"] == {"b.py", "c.py"} and deps["web/main.ts"] == {"web/util.ts"}
    assert indeg["b.py"] == 1 and indeg["web/util.ts"] == 1 and "a.py" not in indeg


def test_callee_outranks_wrapper_multiplier(tmp_path):
    root = _mk(tmp_path, {
        "impl.py": "def compress_schema(raw):\n    return raw\n",
        "api.py": "from impl import compress_schema\n\ndef tool_compress_schema(args):\n    return compress_schema(args)\n",
    })
    con = ri._connect(root)
    ri.refresh(root, con)
    rows = con.execute("SELECT * FROM symbols").fetchall()
    mult = ri._graph_multipliers(con, rows, wants_tests=False)
    by = {r["name"]: mult[r["id"]] for r in rows}
    assert by["compress_schema"] > by["tool_compress_schema"]


def test_graph_levers_can_be_disabled(tmp_path, monkeypatch):
    root = _mk(tmp_path, {"a.py": "def f():\n    return 1\n"})
    con = ri._connect(root)
    ri.refresh(root, con)
    monkeypatch.setattr(ri, "GRAPH_CALLEE_BOOST", 1.0)
    monkeypatch.setattr(ri, "IMPORT_NEIGHBOR_BOOST", 1.0)
    monkeypatch.setattr(ri, "CENTRALITY_WEIGHT", 0.0)
    assert ri._graph_multipliers(con, con.execute("SELECT * FROM symbols").fetchall(), False) == {}


def test_docs_rank_below_code_unless_asked(tmp_path):
    root = _mk(tmp_path, {
        "README.md": "# Tool schema compression\nCompresses the schema.\n",
        "code.py": "def compress_tool_schema(s):\n    return s\n",
    })
    assert ri.search(root, "tool schema compression")["hits"][0]["path"] == "code.py"
    assert ri.search(root, "readme tool schema compression")["hits"][0]["path"] == "README.md"


def test_golden_top1_floor():
    """Quality floor over all golden queries (dev + held-out). Baseline before this work: recall@5 0.889, top-1 0.611."""
    from contextgate_core import eval_retrieval as ev

    g = ev.evaluate_golden(ROOT)["all"]
    assert g["recall@5"] >= 0.9 and g["top1"] >= 0.7, g


# ── TypeScript parser regressions (found by running against a real TS repo) ──
TS_REAL = '''import { MCPTool } from './types';

export class OptimizeTool implements MCPTool {
  name = 'optimize';
  parameters = {
    type: 'object',
    properties: { dir: { type: 'string' } },
  };

  constructor(private readonly cfg: Config) {}

  async execute(params: {
    testDirectory: string;
    include?: string[];
  }): Promise<Result> {
    const files = await this.findFiles(params.testDirectory);
    return this.build(files);
  }

  private build(files: string[]): string {
    const scan = async (dir: string) => {
      return dir;
    };
    return `Prompt with { braces } and ${files.length} files {
      still inside the template } } }
    `;
  }

  private findFiles = async (d: string): Promise<string[]> => {
    return [d];
  };

  private pattern(): RegExp {
    return /[{}]+\\/x/;
  }

  helper(x: number): number { return x + 1; }
}

export const topLevel = async (n: number) => {
  return n;
};

function plain(a: string) {
  return a;
}
'''


def test_ts_multiline_template_literal_does_not_break_class_span():
    s = _syms("ts", TS_REAL)
    cls = s["OptimizeTool"]
    lines = TS_REAL.split("\n")
    last_brace = max(i for i, l in enumerate(lines[: lines.index("export const topLevel = async (n: number) => {")], 1) if l == "}")
    assert cls["kind"] == "class" and cls["start"] == 3 and cls["end"] == last_brace  # closes at the real final brace


def test_ts_members_multiline_signature_property_fn_and_single_line():
    s = _syms("ts", TS_REAL)
    for m in ("constructor", "execute", "build", "findFiles", "pattern", "helper"):
        assert f"OptimizeTool.{m}" in s, m
    ex = s["OptimizeTool.execute"]
    lines = TS_REAL.split("\n")
    first = lines.index("  async execute(params: {") + 1
    closing = next(i for i, l in enumerate(lines, 1) if i > first and l == "  }")
    assert (ex["start"], ex["end"]) == (first, closing)  # multi-line `params: {` signature spans to the method's closing brace
    assert s["OptimizeTool.helper"]["start"] == s["OptimizeTool.helper"]["end"]
    assert "findFiles" in s["OptimizeTool.execute"]["calls"] and "build" in s["OptimizeTool.execute"]["calls"]


def test_ts_ignores_nested_helpers_and_class_property_object_literals():
    s = _syms("ts", TS_REAL)
    assert "scan" not in s and "name" not in s and "parameters" not in s  # locals / properties are not symbols
    assert {"topLevel", "plain"} <= set(s)


SPEC = '''import { test, expect } from '@playwright/test';

test.describe('Login Functionality', () => {
  test.beforeEach(async ({ page }) => {
    await page.goto('/');
  });

  test('should login successfully with valid credentials', async ({ page }) => {
    await expect(page).toHaveURL('/home');
  });

  test.skip('should remember the user', async () => {});

  test.describe('nested group', () => {
    it(`handles ${'x'} titles`, () => {});
  });
});

describe('top suite', () => {
  it('works', () => {});
});
'''


def test_ts_playwright_jest_tests_are_indexed_with_suite_prefix():
    s = _syms("ts", SPEC)
    assert s["Login Functionality"]["kind"] == "suite"
    assert "Login Functionality > should login successfully with valid credentials" in s
    assert "Login Functionality > should remember the user" in s
    assert s["Login Functionality > nested group"]["kind"] == "suite"
    assert s["top suite > works"]["kind"] == "test"
    assert not any("beforeEach" in n for n in s)


def test_ts_mask_preserves_length_and_lines():
    masked = ri._mask_ts(TS_REAL + SPEC)
    assert len(masked) == len(TS_REAL + SPEC) and masked.count("\n") == (TS_REAL + SPEC).count("\n")
    assert "Prompt with" not in masked and "still inside" not in masked


def test_test_titles_are_searchable(tmp_path):
    root = _mk(tmp_path, {"tests/login.spec.ts": SPEC})
    out = ri.search(root, "login successfully with valid credentials", recency=False)
    assert out["hits"] and out["hits"][0]["kind"] == "test"


def test_name_matches_outrank_long_docstrings(tmp_path, monkeypatch):
    """A symbol whose NAME holds the query terms should beat one that merely repeats them in a long docstring."""
    stuff = "run test tool grep pattern " * 12
    root = _mk(tmp_path, {
        "a.py": "def run_test_tool(x):\n    return x\n",
        "b.py": f'def summarize_logs(x):\n    """{stuff}"""\n    return x\n',
    })
    assert ri.search(root, "run test tool grep pattern", recency=False)["hits"][0]["name"] == "run_test_tool"
    monkeypatch.setattr(ri, "NAME_MATCH_BOOST", 0.0)
    assert ri.search(root, "run test tool grep pattern", recency=False)["hits"][0]["name"] == "summarize_logs"  # boost is what flips it


def test_doc_headings_do_not_satisfy_the_code_gate(tmp_path):
    root = _mk(tmp_path, {"README.md": "# Acme Test Framework\nintro\n## Framework Overview\nmore\n",
                          "svc.py": "def charge_card(amount):\n    return amount\n"})
    assert ri.build_capsule(root, "acme test framework overview")["reason"] != "ok"
    assert ri.build_capsule(root, "readme acme framework overview")["reason"] == "ok"  # asking about docs re-enables them


def test_path_like_words_do_not_trigger_test_intent(tmp_path):
    root = _mk(tmp_path, {"tests/test_dir.py": "def test_git_directory_works():\n    pass\n",
                          "util.py": "def other():\n    pass\n"})
    q = "my working directory is /home/u/Acme-Test-Framework and it is a git repository"
    assert ri.build_capsule(root, q)["reason"] != "ok"  # 'Test' inside a kebab-case path is not a request about tests
    assert ri.build_capsule(root, "test git directory works")["reason"] == "ok"  # a real test question still passes


def test_default_floor_blocks_weak_matches():
    assert ri.MIN_CONFIDENCE == 0.34


# ── find_references ───────────────────────────────────────────────────────────
REFS = {
    "core.py": "def charge(amount):\n    return amount\n\n\nclass Billing:\n    def pay(self, amount):\n        return charge(amount)\n",
    "api.py": "from core import charge\n\n\ndef checkout(a):\n    # charge the card\n    return charge(a)\n\n\nLABEL = 'charge'\n",
    "tests/test_core.py": "from core import charge\n\n\ndef test_charge():\n    assert charge(1) == 1\n",
    "docs.md": "# Billing\nCall charge() to bill.\n",
    "other.py": "def recharge(x):\n    return x\n\n\ncharger = 1\n",
}


def test_find_references_ranks_definitions_callers_then_mentions(tmp_path):
    out = ri.find_references(_mk(tmp_path, REFS), "charge", token_budget=2000)
    assert [d["path"] for d in out["definitions"]] == ["core.py"] and out["definitions"][0]["kind"] == "function"
    names = [c["name"] for c in out["callers"]]
    assert names == ["checkout", "Billing.pay", "test_charge"] or set(names) == {"checkout", "Billing.pay", "test_charge"}
    assert names.index("test_charge") == len(names) - 1  # code callers before test callers
    t = out["text"]
    assert t.index("definitions:") < t.index("callers") < t.index("mentions")
    assert t.index("api.py:") < t.index("tests/test_core.py:") < t.index("docs.md:")  # code, then tests, then docs
    assert "recharge" not in t and "charger" not in t  # whole-word matching only
    assert "def charge" not in t.split("mentions")[1]  # the definition line is not repeated as a mention
    assert out["counts"]["definitions"] == 1 and not out["truncated"]


def test_find_references_prefers_call_sites_over_strings_and_comments(tmp_path):
    out = ri.find_references(_mk(tmp_path, REFS), "charge", token_budget=2000)
    lines = out["text"].split("mentions")[1].split("\n")
    start = lines.index("api.py:") + 1  # this file's block inside the mentions section
    shown = []
    for l in lines[start:]:
        if not l.startswith("  L"):
            break
        shown.append(l.strip())
    api = "\n".join(shown)
    assert shown == sorted(shown, key=lambda l: int(l[1:].split(":")[0]))  # displayed in line order
    assert any("return charge(a)" in l for l in shown) and any("# charge the card" in l for l in shown)
    assert any("LABEL" in l for l in shown)
    # ranking: with a 1-line-per-file cap the call site (not the comment or the string literal) is the one that survives
    ranked = ri.find_references(_mk(tmp_path / "r", {"api.py": REFS["api.py"]}), "charge", limit=1, token_budget=2000)["text"]
    assert "return charge(a)" in ranked and "# charge the card" not in ranked and "LABEL" not in ranked


def test_find_references_budget_include_tests_and_limit(tmp_path):
    root = _mk(tmp_path, {**REFS, **{f"m{i}.py": f"from core import charge\nx{i} = charge({i})\n" for i in range(40)}})
    small = ri.find_references(root, "charge", token_budget=100)
    assert small["truncated"] and small["tokens"] <= 140 and "truncated" in small["text"]
    no_tests = ri.find_references(root, "charge", include_tests=False, token_budget=4000)
    assert "tests/test_core.py" not in no_tests["text"] and "test_charge" not in no_tests["text"]  # not even as a caller
    assert no_tests["counts"]["mentions"] < \
        ri.find_references(root, "charge", token_budget=4000)["counts"]["mentions"]
    few = ri.find_references(root, "charge", limit=3, token_budget=4000)
    assert sum(1 for l in few["text"].split("\n") if l.startswith("  L")) == 3 and few["truncated"]


def test_find_references_dotted_names_and_class_context(tmp_path):
    root = _mk(tmp_path, {
        "page.py": "class Base:\n    def click(self):\n        return 1\n",
        "login.py": "from page import Base\n\n\nclass Login(Base):\n    def go(self):\n        return self.click()\n",
        "noise.py": "def helper(page):\n    return page.click()\n",
    })
    out = ri.find_references(root, "Base.click", token_budget=2000)
    assert [d["name"] for d in out["definitions"]] == ["Base.click"]
    t = out["text"]
    assert t.index("login.py:") < t.index("noise.py:")  # files that mention Base outrank lexical lookalikes


def test_find_references_innermost_callers_only_and_no_container_of_the_definition(tmp_path):
    ts = ("export class Svc {\n  run() {\n    return helper(1);\n  }\n  helper2() {\n    return 2;\n  }\n}\n\n"
          "export function helper(x: number) {\n  return x;\n}\n")
    out = ri.find_references(_mk(tmp_path, {"svc.ts": ts}), "helper")
    assert [c["name"] for c in out["callers"]] == ["Svc.run"]  # not the enclosing class Svc as well
    holder = ("export class Base {\n  click() {\n    return locator.click();\n  }\n}\n")
    out = ri.find_references(_mk(tmp_path / "x", {"base.ts": holder}), "Base.click")
    assert out["callers"] == []  # the class around the definition is not a caller of it


def test_find_references_validation_and_redaction(tmp_path):
    root = _mk(tmp_path, {"a.py": "def f(x):\n    return x\n\n\nf('sk-abcdefghijklmnopqrstuvwxyz123456')\n"})
    for bad in ("", "a b", "1x", "x;y", "a..b"):
        with pytest.raises(ValueError):
            ri.find_references(root, bad)
    out = ri.find_references(root, "f")
    assert "sk-abcdef" not in out["text"] and "[REDACTED]" in out["text"]


def test_find_references_callers_come_from_usages_not_stored_call_lists(tmp_path):
    """Regression: stored call lists drop common names (warn/log/error), so callers of `warn` were always empty."""
    ts = ("export class Logger {\n  warn(m: string) {\n    return m;\n  }\n}\n\n"
          "export class Svc {\n  run() {\n    logger.warn('x');\n    return 1;\n  }\n}\n")
    out = ri.find_references(_mk(tmp_path, {"app.ts": ts}), "Logger.warn")
    assert [c["name"] for c in out["callers"]] == ["Svc.run"]
    assert ri.find_references(_mk(tmp_path / "d", {"d.md": "# Heading\nCall charge() here.\n", "a.py": "def charge():\n    pass\n"}),
                              "charge")["callers"] == []  # prose never makes a heading a caller


# ── symlinks (security) ───────────────────────────────────────────────────────
def _git_repo(tmp_path):
    import subprocess
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    (repo / "app.py").write_text("def real_function():\n    return 1\n")
    return repo


def _add_all(repo):
    import subprocess
    subprocess.run(["git", "-C", str(repo), "add", "-A"], check=True)


def test_a_symlink_to_a_file_outside_the_repo_is_never_indexed_or_read(tmp_path):
    outside = tmp_path / "outside.py"
    outside.write_text("def stolen_secret_function():\n    return 'PRIVATE'\n")
    repo = _git_repo(tmp_path)
    os.symlink(outside, repo / "innocent.py")
    _add_all(repo)
    ri.refresh(str(repo))
    assert ri.find_symbol(str(repo), "stolen_secret_function") == []
    assert ri.find_symbol(str(repo), "real_function")  # normal files still indexed
    assert "PRIVATE" not in json.dumps(ri.find_references(str(repo), "stolen_secret_function"))
    with pytest.raises(ValueError):
        ri.get_slice(str(repo), "innocent.py", 1, 2)


def test_a_symlink_with_an_innocent_name_to_a_secret_inside_the_repo_is_refused(tmp_path):
    repo = _git_repo(tmp_path)
    (repo / ".env").write_text("API_KEY=sk-live-should-never-leak\n")
    os.symlink(repo / ".env", repo / "notes.md")
    _add_all(repo)
    ri.refresh(str(repo))
    assert all(f["path"] != "notes.md" for f in ri._connect(str(repo)).execute("SELECT path FROM files"))
    with pytest.raises(ValueError):
        ri.get_slice(str(repo), "notes.md", 1, 1)


def test_files_reached_through_a_symlinked_directory_are_refused(tmp_path):
    ext = tmp_path / "ext"
    ext.mkdir()
    (ext / "lib.py").write_text("def external_lib():\n    pass\n")
    repo = _git_repo(tmp_path)
    os.symlink(ext, repo / "vendor")
    assert ri.resolve_inside(str(repo), "vendor/lib.py") is None
    with pytest.raises(ValueError):
        ri.get_slice(str(repo), "vendor/lib.py", 1, 2)


def test_a_symlink_indexed_by_an_older_version_is_removed_on_refresh(tmp_path):
    outside = tmp_path / "outside.py"
    outside.write_text("def leaked_before_fix():\n    pass\n")
    repo = _git_repo(tmp_path)
    os.symlink(outside, repo / "x.py")
    _add_all(repo)
    con = ri._connect(str(repo))
    ri._store_file(con, "x.py", "python", outside.read_text(), "deadbeef", os.stat(outside))  # what 0.6.0 stored
    con.commit()
    assert ri.find_symbol(str(repo), "leaked_before_fix") == []  # find_symbol refreshes first, which drops the link


# ── git worktrees and concurrency ─────────────────────────────────────────────
def _git_cmd(*args):
    import subprocess
    subprocess.run(["git", *args], check=True, capture_output=True)


def _repo_with_worktree(tmp_path):
    repo = tmp_path / "main"
    repo.mkdir()
    _git_cmd("init", "-q", str(repo))
    (repo / ".gitignore").write_text("generated.py\n")
    (repo / "app.py").write_text("def app():\n    pass\n")
    _git_cmd("-C", str(repo), "add", "-A")
    _git_cmd("-C", str(repo), "-c", "user.email=t@t", "-c", "user.name=t", "commit", "-q", "-m", "init")
    wt = tmp_path / "wt"
    _git_cmd("-C", str(repo), "worktree", "add", "-q", str(wt))
    (wt / "generated.py").write_text("def should_be_ignored():\n    pass\n")
    return repo, wt


def test_a_git_worktree_is_detected_and_its_gitignore_respected(tmp_path):
    """In a worktree `.git` is a FILE; 0.6.0 fell back to a plain walk and indexed gitignored files."""
    _, wt = _repo_with_worktree(tmp_path)
    assert (wt / ".git").is_file() and ri.in_git_worktree(str(wt))
    assert sorted(ri.iter_repo_files(str(wt))) == ["app.py"]


def test_a_subdirectory_of_a_repo_counts_as_inside_git(tmp_path):
    repo, _ = _repo_with_worktree(tmp_path)
    (repo / "pkg").mkdir()
    assert ri.in_git_worktree(str(repo / "pkg")) and not ri.in_git_worktree(str(tmp_path))


def test_index_database_uses_wal_and_a_busy_timeout(tmp_path):
    (tmp_path / "a.py").write_text("x = 1\n")
    con = ri._connect(str(tmp_path))
    assert con.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
    assert con.execute("PRAGMA busy_timeout").fetchone()[0] == 2000


def test_a_reader_is_not_blocked_while_another_connection_writes(tmp_path):
    (tmp_path / "a.py").write_text("def a():\n    pass\n")
    ri.refresh(str(tmp_path))
    writer = ri._connect(str(tmp_path))
    writer.execute("BEGIN IMMEDIATE")  # _connect must not leave a transaction open, or this raises
    writer.execute("UPDATE files SET size = size")  # an open write transaction, as during a refresh
    import sqlite3, time
    r = sqlite3.connect(codecache.index_path(str(tmp_path)), timeout=0.2)
    t = time.perf_counter()
    assert r.execute("SELECT count(*) FROM files").fetchone()[0] == 1
    assert time.perf_counter() - t < 0.1
    writer.rollback()

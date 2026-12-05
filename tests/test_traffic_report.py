import json
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_report_counts_parts_and_lists_rewrites(tmp_path):
    rec = tmp_path / "t.jsonl"
    body = {"model": "m", "system": "Working directory: /work/demo-repo\nYou are helpful.",
            "tools": [{"name": "Bash", "description": "Runs a command.", "input_schema": {"type": "object"}}],
            "messages": [{"role": "user", "content": [{"type": "text", "text": "Could you please basically fix the bug in order to ship it."}]}]}
    rec.write_text(json.dumps({"ts": 1, "body": body}) + "\n" + "not json\n")
    out = tmp_path / "r.md"
    p = subprocess.run([sys.executable, os.path.join(ROOT, "tools", "traffic_report.py"), str(rec), "--out", str(out)],
                       capture_output=True, text=True, env={**os.environ, "PYTHONPATH": ROOT})
    assert p.returncode == 0, p.stderr
    text = out.read_text()
    assert "## /work/demo-repo" in text and "| typed user text |" in text and "| system prompt |" in text
    assert "Requests: 1; changed by the gate: 1" in text and "1 lines were skipped" in text
    assert "| tool definitions: descriptions |" in text and oct(os.stat(out).st_mode & 0o777) == "0o600"

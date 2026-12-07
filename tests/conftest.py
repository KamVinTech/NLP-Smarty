import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


@pytest.fixture(autouse=True)
def _isolated_code_cache(tmp_path_factory, monkeypatch):
    """Tests never read or write the developer's real ~/.cache/contextgate (subprocesses inherit this too)."""
    monkeypatch.setenv("CONTEXTGATE_CACHE_DIR", str(tmp_path_factory.mktemp("cg-cache")))

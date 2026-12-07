"""Read-only git queries. L0 of the cache: git already knows the content hash of every tracked, unmodified file."""
from __future__ import annotations

import hashlib
import os
import subprocess

_IN_GIT: dict[str, bool] = {}


def git(root: str, *args: str) -> list[str] | None:
    try:
        p = subprocess.run(["git", "-C", root, *args], capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.SubprocessError):
        return None
    return p.stdout.splitlines() if p.returncode == 0 else None


def _git_z(root: str, *commands: tuple[str, ...]) -> list[list[str]] | None:
    """Run several git commands at once (process start-up dominates them) and return each one's NUL-separated output:
    exact paths, no quoting of spaces or non-ASCII names. None if any of them fails."""
    procs: list[subprocess.Popen] = []
    try:
        for args in commands:
            procs.append(subprocess.Popen(["git", "-C", root, *args], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL))
        outputs = [p.communicate(timeout=30)[0] for p in procs]
    except (OSError, subprocess.SubprocessError):
        return None
    finally:
        for p in procs:
            if p.poll() is None:
                p.kill()
                p.communicate()
    if any(p.returncode != 0 for p in procs):
        return None
    return [[os.fsdecode(x) for x in out.split(b"\0") if x] for out in outputs]


def in_git_worktree(root: str) -> bool:
    """True inside any git work tree. `isdir(root/.git)` is wrong for `git worktree` checkouts (there `.git` is a file,
    and Claude desktop runs every session in one) and for subdirectories of a repository."""
    key = os.path.abspath(root)
    if key not in _IN_GIT:
        _IN_GIT[key] = (git(key, "rev-parse", "--is-inside-work-tree") or [""])[0].strip() == "true"
    return _IN_GIT[key]


def blob_id(data: bytes) -> str:
    """The same hash git uses for file content, so tracked and untracked files share one key space."""
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def matches_blob(data: bytes, expected: str) -> bool:
    """True if these working-tree bytes are the content `expected` names (also with core.autocrlf line endings)."""
    return blob_id(data) == expected or (b"\r\n" in data and blob_id(data.replace(b"\r\n", b"\n")) == expected)


def listing(root: str) -> tuple[dict[str, str], set[str], set[str]] | None:
    """({path: blob_id} for tracked files that match the git index, {paths to look at on disk}, {uncommitted paths}).

    The second set is modified + deleted + untracked-but-not-ignored; the third also has staged changes (used to rank what
    you are working on). Paths are relative to `root`. Symlinks and submodules are omitted. None when git cannot answer (the caller then walks the directory).
    """
    outputs = _git_z(root, ("ls-files", "-s", "-z"), ("diff-files", "--name-only", "-z", "--relative"),
                     ("ls-files", "--others", "--exclude-standard", "-z"),
                     ("diff", "--cached", "--name-only", "-z", "--relative"))
    if outputs is None:
        return None
    staged, changed, untracked, cached = outputs
    dirty = set(changed) | set(untracked)
    clean: dict[str, str] = {}
    for entry in staged:
        meta, _, path = entry.partition("\t")
        mode, blob = meta.split(" ")[:2]
        if mode not in ("100644", "100755"):  # 120000 symlink, 160000 submodule: never read
            dirty.discard(path)
        elif path not in dirty:
            clean[path] = blob
    return clean, dirty, dirty | set(cached)

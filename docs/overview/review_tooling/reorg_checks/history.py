"""Per-commit rename check: a move commit may only move files to their mapped homes."""
from __future__ import annotations

import subprocess
from pathlib import Path

from .mapping import to_new, to_old


def _git(repo: Path, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["git", "-c", "core.quotepath=off", "-c", "diff.renameLimit=0",
                           "-C", str(repo), *args], capture_output=True)


def _entries(repo: Path, commit: str):
    done = _git(repo, "show", "-M", "--name-status", "-z", "--format=", commit)
    if done.returncode != 0:
        raise RuntimeError(f"git show failed for {commit}: {done.stderr.decode(errors='replace')}")
    parts = [p.decode("utf-8", errors="replace") for p in done.stdout.split(b"\0") if p]
    i = 0
    while i < len(parts):
        status = parts[i]
        if status[0] in "RC":
            yield status, parts[i + 1], parts[i + 2]
            i += 3
        else:
            yield status, None, parts[i + 1]
            i += 2


def _same_content(repo: Path, commit: str, new: str, old: str) -> bool:
    a = _git(repo, "show", f"{commit}:{new}")
    b = _git(repo, "show", f"{commit}^:{old}")
    return a.returncode == 0 and b.returncode == 0 and a.stdout == b.stdout


def check_commit(repo: Path, commit: str, code_edits: set[str], added: set[str]) -> list[str]:
    repo = Path(repo)
    problems: list[str] = []
    for status, old, path in _entries(repo, commit):
        kind = status[0]
        if kind == "D":
            problems.append(f"D {path}: deleted")
        elif kind == "A":
            if path not in added:
                problems.append(f"A {path}: not in added")
        elif kind == "R":
            if status != "R100" and path not in code_edits:
                problems.append(f"{status} {old} -> {path}: content changed and not in code edits")
            if path != to_new(old) and not _same_content(repo, commit, path, to_old(path)):
                problems.append(f"{status} {old} -> {path}: expected {to_new(old)}")
        elif kind == "M":
            if path not in code_edits:
                problems.append(f"M {path}: modified and not in code edits")
        else:
            problems.append(f"{status} {path}: unexpected change")
    return problems

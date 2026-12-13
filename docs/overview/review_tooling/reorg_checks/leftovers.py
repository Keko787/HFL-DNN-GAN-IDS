"""Files still sitting under the old top folders (untracked or ignored), with their new homes."""
from __future__ import annotations

import subprocess
from pathlib import Path

from .mapping import OLD_TOP, to_new

DELETE = "<delete>"


def report(repo: Path) -> list[tuple[str, str]]:
    done = subprocess.run(
        ["git", "-c", "core.quotepath=off", "-C", str(repo), "status", "--porcelain", "-z",
         "--ignored", "--untracked-files=all"], capture_output=True)
    if done.returncode != 0:
        raise RuntimeError(f"git status failed in {repo}: {done.stderr.decode(errors='replace')}")
    parts = [p.decode("utf-8", errors="replace") for p in done.stdout.split(b"\0") if p]
    paths, i = [], 0
    while i < len(parts):
        entry = parts[i]
        paths.append(entry[3:])
        i += 2 if entry[0] in "RC" else 1  # a rename lists its old path next
    rows: list[tuple[str, str]] = []
    seen: set[str] = set()
    for path in paths:
        if path.split("/")[0] not in OLD_TOP:
            continue
        segs = path.split("/")
        if "__pycache__" in segs:
            path = "/".join(segs[:segs.index("__pycache__") + 1]) + "/"
            row = (path, DELETE)
        else:
            row = (path, to_new(path))
        if row[0] not in seen:
            seen.add(row[0])
            rows.append(row)
    return sorted(rows)

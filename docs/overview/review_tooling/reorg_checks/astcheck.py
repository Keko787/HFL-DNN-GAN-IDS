"""Docstring- and comment-insensitive syntax-tree comparison."""
from __future__ import annotations

import ast
import subprocess
from pathlib import Path


def _strip_docstrings(tree: ast.AST) -> ast.AST:
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            body = node.body
            if (body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant)
                    and isinstance(body[0].value.value, str)):
                node.body = body[1:]
    return tree


def _dump(src: str) -> str:
    return ast.dump(_strip_docstrings(ast.parse(src)), include_attributes=False)


def same_ast(old_src: str, new_src: str) -> bool:
    """True when the two sources differ only in comments, blank lines and docstrings.
    Source that does not parse (legacy Python 2 code) must match exactly."""
    try:
        return _dump(old_src) == _dump(new_src)
    except (SyntaxError, ValueError, RecursionError):
        return old_src == new_src


def _git(repo: Path, *args: str) -> bytes:
    done = subprocess.run(["git", "-c", "core.quotepath=off", "-C", str(repo), *args], capture_output=True)
    if done.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)} failed: {done.stderr.decode(errors='replace').strip()}")
    return done.stdout


def _show(repo: Path, rev: str, path: str) -> str:
    return _git(repo, "show", f"{rev}:{path}").decode("utf-8", errors="replace")


def check_branch(repo: Path, base: str, head: str, code_edits: set[str]) -> list[str]:
    """Compare every modified or renamed .py file between ``base`` and ``head``.
    ``code_edits`` lists the new-layout paths whose code was meant to change;
    they are skipped. A .py file that was added or deleted (not detected as a
    rename) and is not in ``code_edits`` is reported too."""
    raw = _git(Path(repo), "diff", "-M", "-z", "--name-status", base, head, "--", "*.py")
    tokens = [t.decode("utf-8", errors="replace") for t in raw.split(b"\0") if t]
    problems: list[str] = []
    i = 0
    while i < len(tokens):
        status = tokens[i]
        letter = status[0]
        if letter in "RC":
            old, new = tokens[i + 1], tokens[i + 2]
            i += 3
        else:
            old = new = tokens[i + 1]
            i += 2
        if new in code_edits:
            continue
        if letter in "AD":
            problems.append(f"{new}: .py file was {'added' if letter == 'A' else 'deleted'}, not renamed")
        elif letter in "MRC" and not same_ast(_show(Path(repo), base, old), _show(Path(repo), head, new)):
            problems.append(f"{new}: syntax tree differs from {old}")
    return problems

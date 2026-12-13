"""Static audit of every path the code computes.

The audit reads each tracked ``.py`` file that belongs to the old layout (or
its new home), works out where every path-building expression points, and
records the result. Run it on the original tree and on a moved tree, then
``compare`` the two: an empty list means every path lands on the same target
as before, with moved targets mapped to their new homes.

Targets are repo-relative POSIX paths. They are never clamped at a filesystem
root, so a path with too many ``../`` keeps its depth.
"""
from __future__ import annotations

import ast
import json
import os
import posixpath
import re
import subprocess
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path

from .mapping import OLD_TOP, to_new, to_old

PROVIDED_NAMES = ("App", "Config", "hermes", "experiments")
TOOL_DIR = "docs/overview/review_tooling/reorg_checks/"  # the checks themselves are not audited
_ABSOLUTE = re.compile(r"^(/|[A-Za-z]:)")


@dataclass(frozen=True)
class PathRecord:
    file: str           # new-layout path of the audited file
    line: int
    kind: str           # "cwd" | "syspath" | "file" | "unresolved"
    literal: str
    target: str         # repo-relative, normalized, new layout for in-repo paths
    exists: bool | None  # only set when the tree is audited at its real location
    provides: tuple = ()  # syspath only: which of PROVIDED_NAMES the entry makes importable


# ---------------------------------------------------------------- file lists

def tracked_files(tree: Path, glob: str | None = None) -> list[str]:
    """Repo-relative POSIX paths of the tracked files (all files when the
    folder is not a git checkout, as in the unit tests). Files that are in the
    index but missing from the folder are left out."""
    tree = Path(tree)
    if (tree / ".git").exists():
        cmd = ["git", "-c", "core.quotepath=off", "-C", str(tree), "ls-files", "-z"]
        if glob:
            cmd += ["--", glob]
        done = subprocess.run(cmd, capture_output=True)
        if done.returncode != 0:
            raise RuntimeError(f"git ls-files failed in {tree}: {done.stderr.decode(errors='replace')}")
        names = [os.fsdecode(b) for b in done.stdout.split(b"\0") if b]
    else:
        names = [p.relative_to(tree).as_posix() for p in tree.rglob("*")
                 if p.is_file() and ".git" not in p.relative_to(tree).parts]
        if glob:
            suffix = glob.lstrip("*")
            names = [n for n in names if n.endswith(suffix)]
    return sorted(n for n in names if (tree / n).is_file())


# ---------------------------------------------------------------- run folder

def run_folder(tree: Path, rel: str) -> str:
    """The folder the program is launched from, in this tree's layout."""
    old = to_old(rel)
    in_new_layout = to_new(rel) == rel and old != rel
    if old.startswith("App/TrainingApp/") or old.startswith("Config/"):
        # Launched from the Client folder, wherever that sits in this tree.
        for candidate in (to_new("App/TrainingApp/Client"), "App/TrainingApp/Client"):
            if (Path(tree) / candidate).is_dir():
                return candidate
        folder = "App/TrainingApp/Client"
    else:
        parts = old.split("/")
        if old.startswith("App/InferenceApp/") and len(parts) > 3:
            folder = "/".join(parts[:3])
        else:
            folder = posixpath.dirname(old) or "."
    # Its own folder: follow the layout the file itself is in.
    return to_new(folder) if in_new_layout else folder


# ---------------------------------------------------------------- path maths

def _up(path: str) -> str:
    return posixpath.normpath(posixpath.join(path, ".."))


def _join(base: str, tail: str):
    tail = tail.replace("\\", "/")
    if _ABSOLUTE.match(tail):
        return None
    return posixpath.normpath(posixpath.join(base, tail))


def _is_dotdot_literal(text: str) -> bool:
    text = text.replace("\\", "/")
    return text == ".." or text.startswith("../") or "../" in text


def _call_name(node: ast.Call) -> str:
    f = node.func
    return f.attr if isinstance(f, ast.Attribute) else f.id if isinstance(f, ast.Name) else ""


def _is_syspath_call(node) -> bool:
    return (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
            and node.func.attr in ("append", "insert")
            and ast.unparse(node.func.value) == "sys.path")


_PASS_THROUGH = {"abspath", "realpath", "normpath", "fspath", "str", "expanduser"}
_PATH_CTORS = {"Path", "PurePath", "PosixPath", "PurePosixPath", "WindowsPath", "PureWindowsPath"}


# ------------------------------------------------------------------ auditor

class _Auditor:
    def __init__(self, tree: Path, rel: str, real: bool):
        self.tree = Path(tree)
        self.rel = rel
        self.real = real
        self.file = to_new(rel)
        self.run_dir = run_folder(self.tree, rel)
        self.records: list[PathRecord] = []
        self.deferred: list = []
        self.calls: list[ast.Call] = []

    # -- values: ("S", text), ("P", repo-relative path), ("L", path) for .parents
    def ev(self, n, env):
        if isinstance(n, ast.Constant):
            return ("S", n.value) if isinstance(n.value, str) else None
        if isinstance(n, ast.Name):
            return ("P", self.rel) if n.id == "__file__" else env.get(n.id)
        if isinstance(n, ast.Attribute):
            v = self.ev(n.value, env)
            if v and v[0] == "P" and n.attr == "parent":
                return ("P", _up(v[1]))
            if v and v[0] == "P" and n.attr == "parents":
                return ("L", v[1])
            return None
        if isinstance(n, ast.Subscript):
            v = self.ev(n.value, env)
            idx = n.slice
            if (v and v[0] == "L" and isinstance(idx, ast.Constant)
                    and isinstance(idx.value, int) and idx.value >= 0):
                path = v[1]
                for _ in range(idx.value + 1):
                    path = _up(path)
                return ("P", path)
            return None
        if isinstance(n, ast.BinOp) and isinstance(n.op, ast.Div):
            a, b = self.ev(n.left, env), self.ev(n.right, env)
            if a and b and a[0] == "P" and b[0] == "S":
                joined = _join(a[1], b[1])
                return ("P", joined) if joined is not None else None
            return None
        if isinstance(n, ast.Call):
            return self.ev_call(n, env)
        return None

    def ev_call(self, n: ast.Call, env):
        name = _call_name(n)
        if n.keywords:
            return None
        if isinstance(n.func, ast.Attribute):
            owner = self.ev(n.func.value, env)
            if owner and owner[0] == "P":  # a method on a path
                if name in ("resolve", "absolute", "expanduser", "as_posix") and not n.args:
                    return owner
                if name == "joinpath":
                    return self._fold(owner[1], n.args, env)
                return None
        if name in _PATH_CTORS and n.args:
            first = self.ev(n.args[0], env)
            return self._fold(first[1], n.args[1:], env) if first and first[0] == "P" else None
        if name in _PASS_THROUGH and len(n.args) == 1:
            v = self.ev(n.args[0], env)
            return v if v and v[0] == "P" else None
        if name == "dirname" and len(n.args) == 1:
            v = self.ev(n.args[0], env)
            return ("P", _up(v[1])) if v and v[0] == "P" else None
        if name == "join" and n.args:
            first = self.ev(n.args[0], env)
            return self._fold(first[1], n.args[1:], env) if first and first[0] == "P" else None
        return None

    def _fold(self, base: str, parts, env):
        path = base
        for part in parts:
            v = self.ev(part, env)
            if not v or v[0] != "S":
                return None
            path = _join(path, v[1])
            if path is None:
                return None
        return ("P", path)

    # -- records
    def _exists(self, raw: str):
        if not self.real:
            return None
        root = self.tree.resolve()
        return any(os.path.exists(os.path.normpath(root / cand)) for cand in (raw, to_old(raw)))

    def _provides(self, raw: str):
        base = self.tree / raw
        if not base.is_dir():
            base = self.tree / to_new(raw)
        return tuple(sorted(name for name in PROVIDED_NAMES if (base / name).is_dir()))

    def add(self, node, kind, literal, raw, provides=()):
        self.records.append(PathRecord(
            file=self.file, line=getattr(node, "lineno", 0), kind=kind, literal=literal,
            target=raw if kind == "unresolved" else to_new(raw),
            exists=None if kind == "unresolved" else self._exists(raw), provides=provides))

    def unresolved(self, node, text):
        text = " ".join(text.split())[:200]
        self.add(node, "unresolved", text, text)

    # -- scanning
    def scan(self, n, env):
        if _is_syspath_call(n):
            return self.syspath(n, env)
        if isinstance(n, ast.Call):
            self.calls.append(n)
        try:
            self._scan(n, env)
        finally:
            if isinstance(n, ast.Call):
                self.calls.pop()

    def _scan(self, n, env):
        if not isinstance(n, (ast.Name, ast.Constant, ast.JoinedStr)):
            v = self.ev(n, env)
            if v and v[0] == "P":
                return self.add(n, "file", ast.unparse(n), v[1])
        if isinstance(n, ast.Name):
            if n.id == "__file__":
                self.unresolved(n, ast.unparse(self.calls[-1]) if self.calls else "__file__")
            return
        if isinstance(n, ast.Constant):
            return self.cwd(n, n.value)
        if isinstance(n, ast.JoinedStr):
            first = n.values[0] if n.values else None
            if isinstance(first, ast.Constant):
                self.cwd(n, first.value)
            for part in n.values:
                if isinstance(part, ast.FormattedValue):
                    self.scan(part.value, env)
            return
        for child in ast.iter_child_nodes(n):
            self.scan(child, env)

    def cwd(self, node, text):
        if not isinstance(text, str) or not _is_dotdot_literal(text) or _ABSOLUTE.match(text):
            return
        raw = _join(self.run_dir, text)
        if raw is not None:
            self.add(node, "cwd", text, raw)

    def syspath(self, call: ast.Call, env):
        args = call.args
        arg = args[1] if call.func.attr == "insert" and len(args) > 1 else args[0] if args else None
        if arg is None:
            return
        value, literal, raw = self.ev(arg, env), ast.unparse(arg), None
        if value and value[0] == "P":
            raw = value[1]
        else:
            inner = arg
            while (isinstance(inner, ast.Call) and _call_name(inner) in _PASS_THROUGH and len(inner.args) == 1):
                inner = inner.args[0]
            text = self.ev(inner, env)
            if text and text[0] == "S":
                literal = text[1]
                raw = None if _ABSOLUTE.match(text[1]) else _join(self.run_dir, text[1])
        if raw is None:
            if "__file__" in literal or ".." in literal:
                self.unresolved(call, ast.unparse(call))
            return
        self.add(call, "syspath", literal, raw,
                 provides=() if raw.startswith("..") else self._provides(raw))

    # -- statements
    def block(self, body, env):
        for stmt in body:
            self.stmt(stmt, env)

    def stmt(self, s, env):
        if isinstance(s, ast.Expr) and isinstance(s.value, ast.Constant) and isinstance(s.value.value, str):
            return  # docstring or bare string
        if isinstance(s, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for expr in [*s.decorator_list, *s.args.defaults, *[d for d in s.args.kw_defaults if d]]:
                self.scan(expr, env)
            self.deferred.append((s, env))
            return
        if isinstance(s, ast.Assign):
            self.scan(s.value, env)
            value = self.ev(s.value, env)
            for target in s.targets:
                if isinstance(target, ast.Name):
                    if value:
                        env[target.id] = value
                    else:
                        env.pop(target.id, None)
            return
        if isinstance(s, ast.AnnAssign):
            if s.value is not None:
                self.scan(s.value, env)
                value = self.ev(s.value, env)
                if isinstance(s.target, ast.Name):
                    if value:
                        env[s.target.id] = value
                    else:
                        env.pop(s.target.id, None)
            return
        if isinstance(s, ast.AugAssign):
            self.scan(s.value, env)
            if isinstance(s.target, ast.Name):
                env.pop(s.target.id, None)
            return
        self.children(s, env)

    def children(self, node, env):
        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.stmt):
                self.stmt(child, env)
            elif isinstance(child, ast.expr):
                self.scan(child, env)
            else:
                self.children(child, env)

    def run(self, module: ast.Module):
        env: dict = {}
        self.block(module.body, env)
        while self.deferred:
            fn, outer = self.deferred.pop(0)
            local = dict(outer)
            for a in [*fn.args.posonlyargs, *fn.args.args, *fn.args.kwonlyargs, fn.args.vararg, fn.args.kwarg]:
                if a is not None:
                    local.pop(a.arg, None)
            self.block(fn.body, local)
        return self.records


def audit(tree: Path, real: bool = False) -> list[PathRecord]:
    """Audit one tree. ``real`` also checks which targets exist on disk; use it
    only when the tree sits at its real location."""
    tree = Path(tree)
    records: list[PathRecord] = []
    for rel in tracked_files(tree, "*.py"):
        if to_old(rel).split("/")[0] not in OLD_TOP or rel.startswith(TOOL_DIR):
            continue
        text = (tree / rel).read_bytes().decode("utf-8", errors="replace").lstrip("﻿")
        auditor = _Auditor(tree, rel, real)
        try:
            module = ast.parse(text)
        except (SyntaxError, ValueError, RecursionError):
            auditor.add(None, "unresolved", "<syntax error>", "<syntax error>")
            records.extend(auditor.records)
            continue
        records.extend(auditor.run(module))
    return sorted(records, key=lambda r: (r.file, r.line, r.kind, r.target))


# ------------------------------------------------------------------ compare

def _pair_up(file: str, kind: str, before: list, after: list) -> list[str]:
    remaining = Counter(r.target for r in after)
    gone = []
    for r in before:
        if remaining[r.target] > 0:
            remaining[r.target] -= 1
        else:
            gone.append(r)
    remaining = Counter(r.target for r in before)
    new = []
    for r in after:
        if remaining[r.target] > 0:
            remaining[r.target] -= 1
        else:
            new.append(r)
    out = []
    for old, now in zip(gone, new):
        out.append(f"{file}: {kind} target changed {old.target!r} -> {now.target!r} "
                   f"(literal {old.literal!r} at line {old.line} before, {now.literal!r} at line {now.line} after)")
    for old in gone[len(new):]:
        out.append(f"{file}: {kind} target {old.target!r} (line {old.line}) is missing after")
    for now in new[len(gone):]:
        out.append(f"{file}: {kind} target {now.target!r} (line {now.line}) appears only after")
    return out


def compare(before: list[PathRecord], after: list[PathRecord]) -> list[str]:
    """Empty list means the same outcome. Otherwise one line per difference."""
    problems: list[str] = []
    groups = {"before": defaultdict(list), "after": defaultdict(list)}
    for side, records in (("before", before), ("after", after)):
        for r in records:
            groups[side][(r.file, r.kind)].append(r)

    for file, kind in sorted(set(groups["before"]) | set(groups["after"])):
        b = sorted(groups["before"].get((file, kind), []), key=lambda r: r.line)
        a = sorted(groups["after"].get((file, kind), []), key=lambda r: r.line)
        if kind == "syspath":
            problems += _compare_syspath(file, b, a)
            continue
        problems += _pair_up(file, kind, b, a)
        for target in sorted({r.target for r in b} & {r.target for r in a}):
            was = sum(1 for r in b if r.target == target and r.exists is True)
            now = sum(1 for r in a if r.target == target and r.exists is True)
            if was > now:
                problems.append(f"{file}: {kind} target {target!r} exists before but not after")
    return problems


def _compare_syspath(file: str, b: list, a: list) -> list[str]:
    inside = lambda r: not r.target.startswith("..")  # noqa: E731
    problems = _pair_up(file, "syspath", [r for r in b if not inside(r)], [r for r in a if not inside(r)])
    had = {n for r in b if inside(r) for n in r.provides}
    has = {n for r in a if inside(r) for n in r.provides}
    if had - has:
        problems.append(
            f"{file}: syspath no longer provides {', '.join(sorted(had - has))} "
            f"(targets before {sorted(r.target for r in b if inside(r))}, "
            f"after {sorted(r.target for r in a if inside(r))})")
    return problems


# --------------------------------------------------------------------- json

def dump(records: list[PathRecord], out: Path) -> None:
    Path(out).write_text(json.dumps([asdict(r) for r in records], indent=1) + "\n", encoding="utf-8")


def load(path: Path) -> list[PathRecord]:
    rows = json.loads(Path(path).read_text(encoding="utf-8"))
    return [PathRecord(**{**row, "provides": tuple(row.get("provides", ()))}) for row in rows]

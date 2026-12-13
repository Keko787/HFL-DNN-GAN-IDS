"""Smoke runner for the NIDS programs.

Each program is started in its own folder with the documented launch route
(``PYTHONPATH`` holds the repo root, plus ``hfl_nids`` once that folder
exists). The run records how it ended, the first ``usage:`` or ``MODE=`` line
and the last error line from stderr, so the same programs can be run before
and after the moves and the results compared. Failures are recorded, not fixed.
"""
from __future__ import annotations

import ast
import json
import os
import re
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

from .mapping import to_new

_DETECTION = "App/InferenceApp/Detection"
PROGRAMS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("App/TrainingApp/Client/TrainingClient.py", ("--help",)),
    ("App/TrainingApp/Client/TrainingClient.py", ("--mode", "hermes")),
    ("App/TrainingApp/HFLHost/HFLHost.py", ("--help",)),
    ("App/TrainingApp/HFLHost/HFLHost.py", ("--mode", "hermes")),
    (f"{_DETECTION}/detectIntrusions.py", ("--help",)),
    (f"{_DETECTION}/detectLiveAdversarial_Intrusions.py", ("--help",)),
    (f"{_DETECTION}/detectLiveIntrusions.py", ("--help",)),
    (f"{_DETECTION}/detect_adversarial_intrusion.py", ("--help",)),
    ("App/InferenceApp/Generation/AcGanEvalAndDistribution.py", ("--help",)),
)

_ERROR_LINE = re.compile(r"^[A-Za-z_.]*(Error|Exception)\b")


def _kill_tree(proc: subprocess.Popen) -> None:
    if proc.poll() is not None:
        return
    if sys.platform == "win32":
        subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)], capture_output=True)
    proc.kill()


def _locate(tree: Path, program: str) -> str:
    return to_new(program) if (tree / to_new(program)).exists() else program


def _documented_pythonpath(tree: Path) -> str:
    parts = [str(tree)]
    if (tree / "hfl_nids").is_dir():
        parts.append(str(tree / "hfl_nids"))
    return os.pathsep.join(parts)


def _run_one(tree: Path, program: str, args: tuple[str, ...], timeout_s: int) -> dict:
    rel = _locate(tree, program)
    script = tree / rel
    env = dict(os.environ, PYTHONPATH=_documented_pythonpath(tree), PYTHONUNBUFFERED="1",
               PYTHONDONTWRITEBYTECODE="1", PYTHONIOENCODING="utf-8")
    lines: list[str] = []
    banner_seen = threading.Event()

    with tempfile.TemporaryFile() as err:
        proc = subprocess.Popen(
            [sys.executable, str(script), *args], cwd=script.parent, env=env,
            stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=err)

        def read_stdout():
            for raw in proc.stdout:
                line = raw.decode("utf-8", errors="replace").rstrip("\r\n")
                lines.append(line)
                if line.startswith("MODE="):
                    banner_seen.set()

        reader = threading.Thread(target=read_stdout, daemon=True)
        reader.start()
        killed = None
        deadline = time.monotonic() + timeout_s
        while proc.poll() is None:
            if banner_seen.is_set():
                killed = "banner"
            elif time.monotonic() >= deadline:
                killed = "timeout"
            if killed:
                _kill_tree(proc)
                break
            time.sleep(0.05)
        proc.wait()
        reader.join(timeout=5)
        err.seek(0)
        stderr = err.read().decode("utf-8", errors="replace")

    banner = next((ln for ln in lines if ln.startswith(("usage:", "MODE="))), None)
    shown = {str(tree), tree.as_posix(), str(tree.resolve()), tree.resolve().as_posix()}
    error = None
    for line in stderr.splitlines():
        if _ERROR_LINE.match(line):
            error = line
    if error:
        for name in sorted(shown, key=len, reverse=True):
            error = error.replace(name, "<TREE>")
    return {"program": rel, "args": list(args), "returncode": proc.returncode,
            "killed": killed, "banner": banner, "error": error}


def run(tree: Path, timeout_s: int = 300) -> dict[str, dict]:
    """Run every program in ``PROGRAMS``; keys are ``to_new(program) + args``."""
    tree = Path(tree)
    results = {}
    for program, args in PROGRAMS:
        key = " ".join([to_new(program), *args])
        results[key] = _run_one(tree, program, args, timeout_s)
    return results


# ------------------------------------------------------------- import probe

PROBED_TOP = ("App", "Config", "hermes", "experiments")
ROUTES = ("no_pythonpath", "documented_pythonpath")

_PROBE = """
import sys, os, json, importlib.util
ops, mods = json.loads(sys.argv[1])
for kind, idx, lit in ops:
    p = os.path.abspath(lit)
    sys.path.insert(idx, p) if kind == "insert" else sys.path.append(p)
out = {}
for m in mods:
    try:
        spec = importlib.util.find_spec(m)
        if spec is None:
            out[m] = None
        else:
            loc = spec.origin if spec.origin not in (None, "namespace") else None
            if loc is None:
                locs = list(spec.submodule_search_locations or [])
                loc = locs[0] if locs else None
            out[m] = loc
    except Exception as e:
        out[m] = "!" + type(e).__name__
print(json.dumps(out))
"""


def scan_program(src: str) -> tuple[list[str], list[list]]:
    """Absolute imports of App/Config/hermes/experiments modules, and the
    program's own sys.path literals as ``[kind, index, literal]``, in source order."""
    tree = ast.parse(src)
    modules: list[str] = []
    ops: list[tuple] = []
    for node in ast.walk(tree):
        names: list[str] = []
        if isinstance(node, ast.Import):
            names = [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            names = [node.module]
        for name in names:
            if name.split(".")[0] in PROBED_TOP and name not in modules:
                modules.append(name)
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                and node.func.attr in ("append", "insert") and ast.unparse(node.func.value) == "sys.path"):
            arg = node.args[1] if node.func.attr == "insert" and len(node.args) > 1 else node.args[0] if node.args else None
            while (isinstance(arg, ast.Call) and ast.unparse(arg.func).endswith("abspath") and len(arg.args) == 1):
                arg = arg.args[0]
            if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                idx = 0
                if node.func.attr == "insert" and isinstance(node.args[0], ast.Constant) \
                        and isinstance(node.args[0].value, int):
                    idx = node.args[0].value
                ops.append(((node.lineno, node.col_offset), [node.func.attr, idx, arg.value]))
    return modules, [op for _, op in sorted(ops, key=lambda t: t[0])]


def _where(tree: Path, found) -> str:
    if found is None:
        return "NOT FOUND"
    if found.startswith("!"):
        return found[1:]
    try:
        return to_new(Path(found).resolve().relative_to(tree.resolve()).as_posix())
    except ValueError:
        return "OUTSIDE TREE"


def probe_imports(tree: Path, timeout_s: int = 120) -> dict[str, dict]:
    """For each distinct program: where each App/Config/hermes/experiments
    module it imports would be found, on two routes. No TensorFlow is loaded:
    the probe only calls ``importlib.util.find_spec``."""
    tree = Path(tree)
    result: dict[str, dict] = {}
    for program in dict.fromkeys(p for p, _ in PROGRAMS):
        rel = _locate(tree, program)
        script = tree / rel
        entry: dict = {}
        result[to_new(program)] = entry
        if not script.is_file():
            entry["missing"] = True
            continue
        modules, ops = scan_program(script.read_bytes().decode("utf-8", errors="replace").lstrip("\ufeff"))
        for route in ROUTES:
            env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
            env.update(PYTHONDONTWRITEBYTECODE="1", PYTHONIOENCODING="utf-8")
            if route == "documented_pythonpath":
                env["PYTHONPATH"] = _documented_pythonpath(tree)
            done = subprocess.run([sys.executable, "-c", _PROBE, json.dumps([ops, modules])], cwd=script.parent,
                                  env=env, capture_output=True, timeout=timeout_s, stdin=subprocess.DEVNULL)
            try:
                found = json.loads(done.stdout.decode("utf-8", errors="replace").strip().splitlines()[-1])
            except (IndexError, ValueError):
                found = {m: "!ProbeFailed" for m in modules}
            entry[route] = {m: _where(tree, found.get(m, "!ProbeFailed")) for m in modules}
    return result


def compare_imports(before: dict, after: dict) -> list[str]:
    lines = []
    for program in sorted(set(before) | set(after)):
        b, a = before.get(program), after.get(program)
        if b is None or a is None:
            lines.append(f"{program}: imports present only {'before' if a is None else 'after'}")
            continue
        for route in ROUTES:
            rb, ra = b.get(route, {}), a.get(route, {})
            for module in sorted(set(rb) | set(ra)):
                if rb.get(module) != ra.get(module):
                    lines.append(f"{program}: import {module} via {route}: "
                                 f"{rb.get(module)!r} -> {ra.get(module)!r}")
        if b.get("missing") != a.get("missing"):
            lines.append(f"{program}: program missing before={b.get('missing')} after={a.get('missing')}")
    return lines


def compare(before: dict, after: dict) -> list[str]:
    """Compare two smoke documents ``{"runs": ..., "imports": ...}`` (a bare runs
    dict is accepted too): one line per changed launch result or import location."""
    runs = lambda doc: doc.get("runs", {}) if "imports" in doc or "runs" in doc else doc  # noqa: E731
    lines = compare_runs(runs(before), runs(after))
    if "imports" in before or "imports" in after:
        lines += compare_imports(before.get("imports", {}), after.get("imports", {}))
    return lines


def compare_runs(before: dict, after: dict) -> list[str]:
    """One line per program whose return code, banner or error changed."""
    lines = []
    for key in sorted(set(before) | set(after)):
        b, a = before.get(key), after.get(key)
        if b is None or a is None:
            lines.append(f"{key}: present only {'before' if a is None else 'after'}")
            continue
        for field in ("returncode", "killed", "banner", "error"):
            if b[field] != a[field]:
                lines.append(f"{key}: {field} {b[field]!r} -> {a[field]!r}")
    return lines

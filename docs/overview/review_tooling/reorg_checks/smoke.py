"""Smoke runner for the NIDS programs.

Each program is started in its own folder with the documented launch route
(``PYTHONPATH`` holds the repo root, plus ``hfl_nids`` once that folder
exists). The run records how it ended, the first ``usage:`` or ``MODE=`` line
and the last error line from stderr, so the same programs can be run before
and after the moves and the results compared. Failures are recorded, not fixed.
"""
from __future__ import annotations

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


def _run_one(tree: Path, program: str, args: tuple[str, ...], timeout_s: int) -> dict:
    rel = to_new(program) if (tree / to_new(program)).exists() else program
    script = tree / rel
    pythonpath = [str(tree)]
    if (tree / "hfl_nids").is_dir():
        pythonpath.append(str(tree / "hfl_nids"))
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(pythonpath), PYTHONUNBUFFERED="1",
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


def compare(before: dict, after: dict) -> list[str]:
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

"""model_task puts the NIDS app (hfl_nids/) on the import path for its lazy
``from Config...`` imports, without relying on PYTHONPATH."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]


def test_model_task_puts_hfl_nids_on_the_path():
    code = (
        "import importlib.util\n"
        "import experiments.exp4.model_task as m\n"
        "m._ensure_nids_importable()\n"
        "print(importlib.util.find_spec('Config.modelStructures.NIDS.NIDS_Struct').origin)\n"
    )
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    out = subprocess.run(
        [sys.executable, "-c", code], cwd=REPO, env=env,
        capture_output=True, text=True, check=True,
    ).stdout.strip().splitlines()[-1]
    assert Path(out).resolve().is_relative_to((REPO / "hfl_nids" / "Config").resolve())

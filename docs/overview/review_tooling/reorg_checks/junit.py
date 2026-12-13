"""Compare pytest junit-xml outcomes between two runs."""
from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path

_BAD = ("failed", "error", "skipped")


def outcomes(xml: Path) -> dict[str, str]:
    """Map ``classname::name`` to passed, failed, error or skipped."""
    result: dict[str, str] = {}
    for case in ET.parse(xml).getroot().iter("testcase"):
        key = f"{case.get('classname', '')}::{case.get('name', '')}"
        if case.find("failure") is not None:
            outcome = "failed"
        elif case.find("error") is not None:
            outcome = "error"
        elif case.find("skipped") is not None:
            outcome = "skipped"
        else:
            outcome = "passed"
        if key not in result or outcome in ("failed", "error"):
            result[key] = outcome
    return result


def _module(test_id: str) -> str:
    """The test module part of an id: the classname up to the first ``test_*`` part."""
    parts = test_id.split("::")[0].split(".")
    for i, part in enumerate(parts):
        if part.startswith("test_"):
            return ".".join(parts[: i + 1])
    return ".".join(parts)


def compare(before: dict, after: dict, flaky: frozenset = frozenset()) -> list[str]:
    """One line per id whose outcome changed. Ids in ``flaky`` and ids that
    exist only after are ignored. An id that exists only before is reported,
    unless no id of its test module survives (the test file itself was removed)."""
    surviving = {_module(i) for i in after}
    lines = []
    for test_id in sorted(before):
        if test_id in flaky:
            continue
        if test_id not in after:
            if _module(test_id) in surviving:
                lines.append(f"{test_id}: {before[test_id]} -> missing")
        elif before[test_id] != after[test_id]:
            lines.append(f"{test_id}: {before[test_id]} -> {after[test_id]}")
    return lines


def summary(xml: Path) -> list[str]:
    """Failed, error and skipped ids, one per line, prefixed by the outcome."""
    return sorted(f"{o} {i}" for i, o in outcomes(xml).items() if o in _BAD)

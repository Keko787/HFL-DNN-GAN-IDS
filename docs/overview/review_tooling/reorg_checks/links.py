"""Link comparison and the scan for old-path mentions.

``collect`` works on any tree (original, partly moved, fully moved): file and
target paths go through ``to_new`` so two layouts can be compared record by
record. Targets are resolved from the file's actual location in the tree.
"""
from __future__ import annotations

import fnmatch
import json
import posixpath
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Sequence
from urllib.parse import unquote

from .mapping import to_new
from .paths_audit import TOOL_DIR, tracked_files

SKIP_FILE_PREFIXES = ("results/", "third_party/flight/")  # new-layout names

_MD = re.compile(r"!?\[[^\]]*\]\(\s*(<[^>]*>|[^)\s]+)(?:\s+(?:\"[^\"]*\"|'[^']*'))?\s*\)")
_HTML = re.compile(r"""\b(?:href|src)\s*=\s*(?:"([^"]*)"|'([^']*)')""", re.IGNORECASE)
_SCHEME = re.compile(r"^[a-zA-Z][a-zA-Z0-9+.\-]*:")


@dataclass(frozen=True)
class LinkRecord:
    file: str    # new-layout rel path of the document
    raw: str     # the link text as written
    target: str  # new-layout rel path the link points at
    ok: bool     # the target exists in the tree


def _raw_links(text: str, html: bool):
    for m in _MD.finditer(text):
        yield m.group(1).strip("<>")
    if html:
        for m in _HTML.finditer(text):
            yield m.group(1) if m.group(1) is not None else m.group(2)


def collect(tree: Path) -> list[LinkRecord]:
    tree = Path(tree)
    records: list[LinkRecord] = []
    for rel in tracked_files(tree):
        if not rel.endswith((".md", ".html")):
            continue
        new_file = to_new(rel)
        if new_file.startswith(SKIP_FILE_PREFIXES):
            continue
        text = (tree / rel).read_text(encoding="utf-8", errors="replace")
        for raw in _raw_links(text, rel.endswith(".html")):
            link = raw.strip()
            if not link or link.startswith(("#", "/")) or _SCHEME.match(link):
                continue
            path = unquote(re.split(r"[#?]", link, maxsplit=1)[0])
            if not path:
                continue
            target = posixpath.normpath(posixpath.join(posixpath.dirname(rel), path))
            records.append(LinkRecord(new_file, raw, to_new(target), (tree / target).exists()))
    return records


def dump(records: Sequence[LinkRecord], out: Path) -> None:
    Path(out).write_text(json.dumps([asdict(r) for r in records], indent=1) + "\n", encoding="utf-8")


def load(path: Path) -> list[LinkRecord]:
    return [LinkRecord(**d) for d in json.loads(Path(path).read_text(encoding="utf-8"))]


def compare(before: Sequence[LinkRecord], after: Sequence[LinkRecord]) -> list[str]:
    """Links that worked must still work; links that fail now must have failed before."""
    ok_before = {(r.file, r.target) for r in before if r.ok}
    # A broken link keeps its text when its doc moves, and keeps its target when
    # the text is rewritten, so already-broken means a match on either.
    bad_raw = {(r.file, r.raw) for r in before if not r.ok}
    bad_target = {(r.file, r.target) for r in before if not r.ok}
    ok_after = {(r.file, r.target) for r in after if r.ok}
    problems: list[str] = []
    flagged_raw: set[tuple[str, str]] = set()
    for key in sorted(ok_before - ok_after):
        problems.append(f"{key[0]}: link to {key[1]} worked before and is broken or gone now")
        flagged_raw.update((r.file, r.raw) for r in before if (r.file, r.target) == key)
    # a link whose text is unchanged but now lands elsewhere is already reported above
    for r in after:
        if (not r.ok and (r.file, r.target) not in bad_target and (r.file, r.raw) not in bad_raw
                and (r.file, r.raw) not in flagged_raw):
            problems.append(f"{r.file}: link {r.raw!r} -> {r.target} is broken and was not broken before")
            flagged_raw.add((r.file, r.raw))
    return problems


# ------------------------------------------------------------ old mentions

_PLAIN = ("DeveloperDocs", "FlightFramework", "AppSetup", "ModelArchive", "Presentation Documents")
_MENTION = re.compile(
    r"(?P<plain>" + "|".join(re.escape(n) for n in _PLAIN) + r")/"
    r"|(?:^|(?<=[\s`\"'(\[/>]))(?P<bare>App|Config|Analysis)/")
ALWAYS_SKIPPED = (TOOL_DIR + "**", "tests/unit/test_reorg_checks.py")  # hold old paths as data


def old_mentions(tree: Path, allowed: Sequence[str]) -> list[str]:
    tree = Path(tree)
    skip = (*allowed, *ALWAYS_SKIPPED)
    hits: list[str] = []
    for rel in tracked_files(tree):
        if any(fnmatch.fnmatchcase(rel, g) or fnmatch.fnmatchcase(to_new(rel), g) for g in skip):
            continue
        data = (tree / rel).read_bytes()
        if b"\0" in data[:8192]:
            continue
        for n, line in enumerate(data.decode("utf-8", errors="replace").splitlines(), 1):
            for m in _MENTION.finditer(line):
                start = m.start(m.lastgroup)
                if line[:start].endswith("hfl_nids/"):
                    continue
                hits.append(f"{rel}:{n}: {line.strip()}")
                break
    return hits

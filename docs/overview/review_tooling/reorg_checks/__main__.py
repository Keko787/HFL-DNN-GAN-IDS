"""Command line: py -3.11 -m reorg_checks {paths,ast,junit,smoke,coverage} ...

Each subcommand writes JSON to ``--out`` or compares ``--before`` with
``--after``, and exits 1 on any difference.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

from . import astcheck, junit, mapping, paths_audit, smoke


def _repo_default() -> Path:
    done = subprocess.run(["git", "rev-parse", "--show-toplevel"], capture_output=True, text=True)
    if done.returncode != 0:
        raise SystemExit("not inside a git repository; pass --repo PATH")
    return Path(done.stdout.strip())


def _report(problems: list[str]) -> int:
    for line in problems:
        print(line)
    return 1 if problems else 0


def _write_json(data, out: str) -> None:
    Path(out).write_text(json.dumps(data, indent=1) + "\n", encoding="utf-8")


def cmd_paths(a) -> int:
    if a.tree:
        records = paths_audit.audit(Path(a.tree), real=a.real)
        if a.out:
            paths_audit.dump(records, Path(a.out))
        kinds = {k: sum(1 for r in records if r.kind == k) for k in ("cwd", "syspath", "file", "unresolved")}
        print(f"{len(records)} records: {kinds}")
        return 0
    if a.before and a.after:
        return _report(paths_audit.compare(paths_audit.load(Path(a.before)), paths_audit.load(Path(a.after))))
    raise SystemExit("paths needs --tree (with --out) or --before and --after")


def cmd_ast(a) -> int:
    edits = set(a.code_edit)
    if a.code_edits_file:
        edits |= {ln.strip() for ln in Path(a.code_edits_file).read_text(encoding="utf-8").splitlines()
                  if ln.strip() and not ln.startswith("#")}
    repo = Path(a.repo) if a.repo else _repo_default()
    return _report(astcheck.check_branch(repo, a.base, a.head, edits))


def cmd_junit(a) -> int:
    if a.summary:
        return _report_ok(junit.summary(Path(a.summary)))
    if a.xml:
        data = junit.outcomes(Path(a.xml))
        if a.out:
            _write_json(data, a.out)
        print(f"{len(data)} tests")
        return 0
    if a.before and a.after:
        return _report(junit.compare(junit.outcomes(Path(a.before)), junit.outcomes(Path(a.after)),
                                     frozenset(a.flaky)))
    raise SystemExit("junit needs --summary XML, --xml XML, or --before XML --after XML")


def _report_ok(lines: list[str]) -> int:
    for line in lines:
        print(line)
    return 0


def cmd_smoke(a) -> int:
    if a.tree:
        results = smoke.run(Path(a.tree), timeout_s=a.timeout)
        imports = smoke.probe_imports(Path(a.tree))
        if a.out:
            _write_json({"runs": results, "imports": imports}, a.out)
        for key, r in results.items():
            print(f"{key} | rc={r['returncode']} killed={r['killed']} banner={r['banner']!r} error={r['error']!r}")
        for key, routes in imports.items():
            for route in smoke.ROUTES:
                print(f"{key} | {route} | {routes.get(route, routes)}")
        return 0
    if a.before and a.after:
        load = lambda p: json.loads(Path(p).read_text(encoding="utf-8"))  # noqa: E731
        return _report(smoke.compare(load(a.before), load(a.after)))
    raise SystemExit("smoke needs --tree (with --out) or --before and --after")


def cmd_coverage(a) -> int:
    tree = Path(a.tree)
    listed = []
    for rel in paths_audit.tracked_files(tree):
        if rel.split("/")[0] not in mapping.OLD_TOP:
            continue
        if a.after:
            listed.append(rel)  # still under an old folder: a move was missed
        else:
            new = mapping.to_new(rel)
            if new == rel or new.split("/")[0] in mapping.OLD_TOP:
                listed.append(rel)  # the map has no home for it
    return _report(listed)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="reorg_checks")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("paths", help="audit computed paths, or compare two audits")
    s.add_argument("--tree"); s.add_argument("--real", action="store_true"); s.add_argument("--out")
    s.add_argument("--before"); s.add_argument("--after")
    s.set_defaults(fn=cmd_paths)

    s = sub.add_parser("ast", help="compare syntax trees of moved .py files between two commits")
    s.add_argument("--base", required=True); s.add_argument("--head", required=True)
    s.add_argument("--repo", help="default: git top level of the current folder")
    s.add_argument("--code-edit", action="append", default=[], metavar="PATH",
                   help="new-layout path whose code was meant to change (repeatable)")
    s.add_argument("--code-edits-file", help="file with one such path per line")
    s.set_defaults(fn=cmd_ast)

    s = sub.add_parser("junit", help="compare, summarize or digest pytest junit xml")
    s.add_argument("--before"); s.add_argument("--after")
    s.add_argument("--flaky", nargs="*", default=[], metavar="ID")
    s.add_argument("--summary", metavar="XML", help="print failed, error and skipped ids")
    s.add_argument("--xml", help="write the outcomes of this XML as JSON to --out"); s.add_argument("--out")
    s.set_defaults(fn=cmd_junit)

    s = sub.add_parser("smoke", help="run the NIDS programs, or compare two runs")
    s.add_argument("--tree"); s.add_argument("--out"); s.add_argument("--timeout", type=int, default=300)
    s.add_argument("--before"); s.add_argument("--after")
    s.set_defaults(fn=cmd_smoke)

    s = sub.add_parser("coverage", help="list tracked files the path map has no home for")
    s.add_argument("--tree", required=True)
    s.add_argument("--after", action="store_true", help="list files still under an old folder")
    s.set_defaults(fn=cmd_coverage)
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())

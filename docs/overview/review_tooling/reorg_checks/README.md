# reorg_checks

A one-off proof for the December 2026 repository reorganization: that moving files into the
new layout changed no behavior and left no path or link broken. It is not part of the
architecture review that the rest of this folder produced.

## What it does

| Subcommand | Check |
|---|---|
| `coverage` | Lists tracked files that the old-to-new map has no home for |
| `history` | Checks that one commit only moves files to their mapped homes (the rename check) |
| `paths` | Audits the paths the code computes, and compares two audits |
| `ast` | Compares the syntax trees of the moved `.py` files between two commits; comments, docstrings and listed edits are ignored |
| `junit` | Compares, summarizes or digests pytest junit XML (the test-outcome comparison) |
| `smoke` | Runs the NIDS programs, or compares two runs |
| `links` | Collects the links in the docs, or compares two collections |
| `mentions` | Lists old-path mentions in tracked text files (the old-path scan) |
| `leftovers` | Lists untracked or ignored files still under the old folders |

## How to run

From this folder's parent:

```bash
cd docs/overview/review_tooling
py -3.11 -m reorg_checks --help
py -3.11 -m reorg_checks <subcommand> --help
```

Pass `--tree` as an absolute path to the checkout under test.

## The map

`mapping.py` holds the old-to-new map (`MOVES`, `to_new`) and the protected paths. The
old-to-new tables in the top-level `README.md` and in `docs/README.md` come from it; change
the map first, then the tables.

## Afterwards

`leftovers` is still used locally, to clear what the old folders still hold, and the map is
used to bring older branches forward onto the new layout. Once both are done, this folder and
`tests/unit/test_reorg_checks.py` can be deleted together.

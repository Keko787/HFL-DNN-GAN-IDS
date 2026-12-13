# Provenance of these results

These are the frozen results of the planner optimality analysis
(`experiments/planner_optimality/`). They were produced before the analysis was renamed: the
code then lived at `experiments/cs8050/` and the results at `results/cs8050/` (the old
name). The rename (commit `562774fa`, 13 December 2026) changed no number.

## What ran

| Study | Code commit | Fingerprints recorded in the runs |
|---|---|---|
| Phase 3 (`match`, `reach`) | `124940e4` | none |
| Phase 4 (`placement`, `stopcount`, `route`, `tour`) | `263a4506` (the runs record its parent `d98ad847`: the Phase 4 files were not yet committed) | none |
| Phase 5 (gap, parts switched off, tipping, timing, parallel) | `212b79d6` (results and notes `d82f1aad`) | code hash `4456bb5279c83e0e`, grid hash `0467328033ca150f` |

## What the rename changed

- Module paths (`experiments.cs8050` to `experiments.planner_optimality`), the default
  `--out` folders, test file names, and wording in docstrings and comments.
- The planner's test mule id in `harness.py` (`"cs8050"` to `"planner-optimality"`); the
  planner derives no seed from it.
- The report heading that `phase5_report.py` writes (`report.md`'s first line).
- The renamed code hashes to `6d2f0b09860d7ee2` (`phase5.code_hash()`); runs made now record
  that hash. A grid frozen now hashes to `164b5afe7c430932`, because the grid names two files
  by path (the tricky layouts' module and the tour summary the fitted constant comes from);
  the frozen `grid.json` still hashes to `0467328033ca150f`.

## What it kept

- **The layout seed label.** Every random layout's seed hashes the label `"cs8050"`
  (`layouts.LAYOUT_SEED_LABEL`). Changing it would change every layout, so it stays.
  Likewise the fixed seeds `8050` in the timing sample, the exact-solver test and the
  chart hash salt.
- **Every recorded file, byte for byte.** `phase5/grid.json` still names
  `experiments/cs8050/tricky.py` and `results/cs8050/phase4/tour_summary.json`, and
  `phase5/report/report.md` is headed "CS8050 Phase 5 report": they are records of what
  ran. Their checksums are in `phase5/report/MANIFEST.json`, taken from the files as the
  runs wrote them on Windows, with Windows (CRLF) line endings. Git stores the text files
  with LF line endings: a Windows clone (git's default `core.autocrlf=true`) restores CRLF
  and all 39 checksums match; on Linux or macOS the 8 charts match as they are and the 31
  text files match once their line endings are converted to CRLF.

## Checked after the rename (13 December 2026)

Rerun with the renamed code, compared field by field with the frozen files (clock fields
excluded):

- `runs match`: 528 records and the summary identical.
- `phase4 placement`, `stopcount`, `route`, `tour`: 724, 14, 600 and 360 records and the four summaries identical.
- `phase5_report` on the saved Phase 5 files: 27 of the 29 report files identical; `report.md` differs only in its
  heading line and `MANIFEST.json` only in the report commit and `report.md`'s checksum.
- The analysis's 145 tests pass, and the repository's unit suite (5,912 tests) passes as it did before the rename.

Before the rename, the same Phase 3 and 4 reruns, the report rebuild and a rerun of the twelve tricky
gap cases (`phase5 gap --only tricky`) also came out identical from the old-name code at `d82f1aad`.
The full Phase 5 grid (about 2.5 hours on 10 workers) was not rerun after the rename.

#!/usr/bin/env python3
"""Build the submission copy of the NOMS paper from the review copy.

The review copy (main_with_Risk_price_dwell_step2.tex) marks new text with
\\textcolor{blue}{...} and explains each change in an orange \\changenote{...}.
This script writes a copy with every blue wrapper removed (its text kept) and
every change note deleted, so the PDF prints in black with no notes. Comments are
copied unchanged, including the earlier text kept as comments.

Usage:
    python3 make_submission.py [review.tex] [submission.tex]

Defaults: main_with_Risk_price_dwell_step2.tex -> main_submission.tex, next to
this script. The author block is not in this public repository: add it in
Overleaf before submitting (NOMS 2027 review is single-blind).
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
BLUE = "\\textcolor{blue}{"
NOTE = "\\changenote{"
COUNT = {"blue": 0, "notes": 0}


def balanced_end(s: str, i: int) -> int:
    """Index just past the brace group whose opening brace is at s[i-1]."""
    depth = 1
    while i < len(s):
        c = s[i]
        if c == "\\":
            i += 2
            continue
        if c == "%":
            # a comment inside a group runs to the end of its line
            j = s.find("\n", i)
            i = len(s) if j < 0 else j + 1
            continue
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                return i + 1
        i += 1
    raise ValueError("unbalanced braces")


def strip(s: str) -> str:
    out = []
    i = 0
    while i < len(s):
        if s.startswith(NOTE, i):
            COUNT["notes"] += 1
            i = balanced_end(s, i + len(NOTE))
            continue
        if s.startswith(BLUE, i):
            COUNT["blue"] += 1
            j = balanced_end(s, i + len(BLUE))
            out.append(strip(s[i + len(BLUE):j - 1]))
            i = j
            continue
        c = s[i]
        if c == "\\":
            out.append(s[i:i + 2])
            i += 2
            continue
        if c == "%":
            j = s.find("\n", i)
            j = len(s) if j < 0 else j + 1
            out.append(s[i:j])
            i = j
            continue
        out.append(c)
        i += 1
    return "".join(out)


def main() -> None:
    src = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "main_with_Risk_price_dwell_step2.tex"
    dst = Path(sys.argv[2]) if len(sys.argv) > 2 else HERE / "main_submission.tex"
    text = src.read_text()
    out = strip(text)
    # A table set wholly in blue uses \color{blue} as a declaration.
    out = out.replace("\\centering\n\\color{blue}\n", "\\centering\n")
    dst.write_text(out)
    print(f"{src.name} -> {dst.name}: {COUNT['blue']} blue spans unwrapped, "
          f"{COUNT['notes']} change notes removed")


if __name__ == "__main__":
    main()

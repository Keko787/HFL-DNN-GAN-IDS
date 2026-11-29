#!/usr/bin/env python3
"""Build a marked-up comparison of the NOMS paper against an earlier version.

Writes main_with_Risk_price_dwell_step2_diff.tex: the current draft with
  - new text in blue,
  - deleted text in soft grey,
  - the reason for each change (the \\changenote notes added since the base) in red.

The base is the draft at a git commit (default e5732d4, 20 Nov 2026, the
Overleaf copy before the abstract-driven revision). Both versions are first
cleaned: comments dropped, the review markup \\textcolor{blue}{...} unwrapped,
and change notes that were already in the base removed, so the colors show only
what changed since the base. The comparison itself is made by latexdiff.

Usage:
    python3 make_diff.py [base-commit] [current.tex] [output.tex]
"""
import re
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
NAME = "main_with_Risk_price_dwell_step2.tex"
BLUE = "\\textcolor{blue}{"
NOTE = "\\changenote{"

DIFF_PREAMBLE = r"""
%DIF PREAMBLE: blue = new text, soft grey = deleted text (see make_diff.py)
\providecommand{\DIFadd}[1]{{\color{blue}#1}}
\providecommand{\DIFdel}[1]{{\color{black!40}#1}}
\providecommand{\DIFaddbegin}{}
\providecommand{\DIFaddend}{}
\providecommand{\DIFdelbegin}{}
\providecommand{\DIFdelend}{}
\providecommand{\DIFmodbegin}{}
\providecommand{\DIFmodend}{}
\providecommand{\DIFaddFL}[1]{\DIFadd{#1}}
\providecommand{\DIFdelFL}[1]{\DIFdel{#1}}
\providecommand{\DIFaddbeginFL}{}
\providecommand{\DIFaddendFL}{}
\providecommand{\DIFdelbeginFL}{}
\providecommand{\DIFdelendFL}{}
\newenvironment{DIFnomarkup}{}{}
%DIF END PREAMBLE
"""

# Reasons in red; text inside a note stays red even where latexdiff marks it.
NOTE_STYLE = r"""
% Reasons for the changes, in red (make_diff.py)
\DeclareRobustCommand{\changenote}[1]{{\renewcommand{\DIFadd}[1]{##1}\textcolor{red}{\,[\emph{#1}]}}}
"""

LEGEND = (r"\noindent{\footnotesize\textbf{Changes since %s (commit %s).} "
          r"\textcolor{blue}{Blue: new text.} \textcolor{black!40}{Grey: deleted text.} "
          r"\textcolor{red}{[Red: the reason for a change.]}}\par" "\n")


def strip_comments(s: str) -> str:
    out = []
    for line in s.split("\n"):
        if line.lstrip().startswith("%"):
            continue
        m = re.search(r"(?<!\\)%", line)
        out.append(line[:m.start() + 1] if m else line)
    return "\n".join(out)


def group_end(s: str, i: int) -> int:
    """Index just past the brace group whose opening brace is at s[i-1]."""
    depth = 1
    while i < len(s):
        c = s[i]
        if c == "\\":
            i += 2
            continue
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                return i + 1
        i += 1
    raise ValueError("unbalanced braces")


def norm(t: str) -> str:
    return " ".join(t.split())


def clean(s: str, drop_note) -> str:
    """Unwrap blue spans; drop the change notes for which drop_note(text) is true."""
    out, i = [], 0
    while i < len(s):
        if s.startswith(NOTE, i):
            j = group_end(s, i + len(NOTE))
            if drop_note(s[i + len(NOTE):j - 1]):
                i = j
                continue
            out.append(NOTE + clean(s[i + len(NOTE):j - 1], drop_note) + "}")
            i = j
            continue
        if s.startswith(BLUE, i):
            j = group_end(s, i + len(BLUE))
            out.append(clean(s[i + len(BLUE):j - 1], drop_note))
            i = j
            continue
        if s[i] == "\\":
            out.append(s[i:i + 2])
            i += 2
            continue
        out.append(s[i])
        i += 1
    return "".join(out).replace("\\centering\n\\color{blue}\n", "\\centering\n")


def table_span(s: str, label: str):
    """Start and end of the table environment that holds \\label{label}."""
    k = s.index("\\label{%s}" % label)
    i = s.rindex("\\begin{table", 0, k)
    j = s.index("\\end{table}", k) + len("\\end{table}")
    return i, j


def whole_table(old: str, new: str, label: str):
    """Show a regrouped table whole: its old version in grey, then the new one in blue.

    Cell-by-cell markup breaks the tabular when rows are regrouped, so the table
    is taken out of the comparison and both versions are shown, unmarked by latexdiff.
    """
    i, j = table_span(old, label)
    old_t = old[i:j]
    old = old[:i] + old[j:]
    grey = (old_t.replace("\\label{%s}" % label, "")
                 .replace("\\centering", "\\centering\n\\color{black!40}", 1)
                 .replace("\\caption{", "\\caption{Deleted version: ", 1))
    i, j = table_span(new, label)
    blue = new[i:j].replace("\\centering", "\\centering\n\\color{blue}", 1)
    new = (new[:i] + "\\begin{DIFnomarkup}\n" + grey + "\n\\end{DIFnomarkup}\n\n"
           + "\\begin{DIFnomarkup}\n" + blue + "\n\\end{DIFnomarkup}" + new[j:])
    return old, new


def keep_blue(new: str, label: str) -> str:
    """Keep the review copy's blue in the tabular of the table labelled label.

    latexdiff passes a table resized with \\resizebox through as its new version,
    unmarked, so new cells would print black; the review copy's blue spans there are
    turned into {\\color{blue}...} groups, which clean() leaves in place.
    """
    i, j = table_span(new, label)
    a = new.index("\\begin{tabular", i)
    b = new.index("\\end{tabular}", a)
    out, k = [], a
    while k < b:
        if new.startswith(BLUE, k):
            e = group_end(new, k + len(BLUE))
            out.append("{\\color{blue}" + new[k + len(BLUE):e - 1] + "}")
            k = e
            continue
        if new[k] == "\\":
            out.append(new[k:k + 2])
            k += 2
            continue
        out.append(new[k])
        k += 1
    return new[:a] + "".join(out) + new[b:]


# Figures and tables removed since the base: (label, text in the current draft to place
# it before).
DELETED_FIGURES = [("fig:learning-comparison", "\\changenote{Removed: the learning figure"),
                   ("tab:session", "\\changenote{Replaced: the contact-model table")]


def deleted_figure(old: str, new: str, label: str, anchor: str):
    """Show a figure that the current draft removed, whole and in grey, where it was.

    Without it, latexdiff drops the figure and its label, and the deleted text that
    cites it prints "??". Nothing changes if the label is still in the draft.
    """
    tag = "\\label{%s}" % label
    if tag not in old or tag in new or anchor not in new:
        return old, new
    k = old.index(tag)
    i = max(old.rfind("\\begin{figure", 0, k), old.rfind("\\begin{table", 0, k))
    kind = "figure" if old.startswith("\\begin{figure", i) else "table"
    env = kind + "*" if old.startswith("\\begin{%s*}" % kind, i) else kind
    j = old.index("\\end{%s}" % env, k) + len("\\end{%s}" % env)
    fig = old[i:j].replace("\\centering\n\\color{blue}", "\\centering", 1)
    old = old[:i] + old[j:]
    grey = (fig.replace("\\centering", "\\centering\n\\color{black!40}", 1)
               .replace("\\caption{", "\\caption{Deleted %s: " % kind, 1))
    a = new.index(anchor)
    new = new[:a] + "\\begin{DIFnomarkup}\n" + grey + "\n\\end{DIFnomarkup}\n" + new[a:]
    return old, new


def notes(s: str) -> set:
    found, i = set(), 0
    while True:
        i = s.find(NOTE, i)
        if i < 0:
            return found
        j = group_end(s, i + len(NOTE))
        found.add(norm(s[i + len(NOTE):j - 1]))
        i = j


def main() -> None:
    base = sys.argv[1] if len(sys.argv) > 1 else "e5732d4"
    cur = Path(sys.argv[2]) if len(sys.argv) > 2 else HERE / NAME
    dst = Path(sys.argv[3]) if len(sys.argv) > 3 else HERE / NAME.replace(".tex", "_diff.tex")

    rel = subprocess.run(["git", "ls-files", "--full-name", str(HERE / NAME)],
                         capture_output=True, text=True, cwd=HERE, check=True).stdout.strip()
    old = subprocess.run(["git", "show", f"{base}:{rel}"], capture_output=True, text=True,
                         cwd=HERE, check=True).stdout
    date = subprocess.run(["git", "show", "-s", "--format=%ad", "--date=format:%-d %b %Y", base],
                          capture_output=True, text=True, cwd=HERE, check=True).stdout.strip()
    new = cur.read_text()

    old = strip_comments(old)
    new = strip_comments(new)
    old_notes = notes(old)
    new = keep_blue(new, "tab:scheduler_comparison")
    old = clean(old, lambda t: True)
    new = clean(new, lambda t: norm(t) in old_notes)
    old, new = whole_table(old, new, "tab:arms")
    for label, anchor in DELETED_FIGURES:
        old, new = deleted_figure(old, new, label, anchor)

    with tempfile.TemporaryDirectory() as tmp:
        a, b, pre = Path(tmp, "old.tex"), Path(tmp, "new.tex"), Path(tmp, "pre.tex")
        a.write_text(old)
        b.write_text(new)
        pre.write_text(DIFF_PREAMBLE)
        # MINWORDSBLOCK: shared runs shorter than this many words are folded into the
        # change, so a rewritten passage shows as old text then new text instead of
        # interleaved words; small edits inside unchanged text stay word by word.
        diff = subprocess.run(["latexdiff", f"--preamble={pre}", "--graphics-markup=none",
                               "--math-markup=coarse", "--config=MINWORDSBLOCK=40",
                               str(a), str(b)],
                              capture_output=True, text=True, check=True).stdout

    head = (f"% GENERATED by make_diff.py: the current draft compared with commit {base} ({date}).\n"
            "% Blue: new text. Soft grey: deleted text. Red: the reason for a change.\n"
            f"% Edit {cur.name} and rerun; edits here are lost.\n")
    diff = diff.replace("\\begin{document}", NOTE_STYLE + "\\begin{document}", 1)
    diff = diff.replace("\\maketitle", "\\maketitle\n" + LEGEND % (date, base), 1)
    dst.write_text(head + diff)
    print(f"{dst.name}: {diff.count(chr(92) + 'DIFadd{')} additions, "
          f"{diff.count(chr(92) + 'DIFdel{')} deletions, {new.count(NOTE)} reasons, against {base} ({date})")


if __name__ == "__main__":
    main()

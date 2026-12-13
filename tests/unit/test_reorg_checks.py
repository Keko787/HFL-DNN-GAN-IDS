"""Tests for the repository-reorganization check package (reorg_checks).

The package lives in docs/overview/review_tooling/reorg_checks. Every test
builds tiny old/new trees in tmp_path, so nothing here touches the real repo
layout.
"""
from __future__ import annotations

import subprocess
import sys
import textwrap
from pathlib import Path


REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "docs" / "overview" / "review_tooling"))

from reorg_checks import astcheck, history, junit, leftovers, links, mapping, paths_audit, smoke  # noqa: E402
from reorg_checks.__main__ import main as cli_main  # noqa: E402

CLIENT = "App/TrainingApp/Client"
NEW_CLIENT = "hfl_nids/App/TrainingApp/Client"


def make_tree(root: Path, files: dict, dirs=()) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    for d in dirs:
        (root / d).mkdir(parents=True, exist_ok=True)
    for rel, text in files.items():
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(textwrap.dedent(text), encoding="utf-8")
    return root


def old_tree(tmp_path, files, dirs=()):
    return make_tree(tmp_path / "old", files, [CLIENT, *dirs])


def new_tree(tmp_path, files, dirs=()):
    return make_tree(tmp_path / "new", files, [NEW_CLIENT, *dirs])


def targets(records, kind):
    return sorted(r.target for r in records if r.kind == kind)


# ---------------------------------------------------------------- mapping

SAMPLES = [
    ("App/TrainingApp/Client/TrainingClient.py", "hfl_nids/App/TrainingApp/Client/TrainingClient.py"),
    ("DeveloperDocs/HERMES_FL_Scheduler_Design.md", "docs/hermes/HERMES_FL_Scheduler_Design.md"),
    ("DeveloperDocs/paper/noms_review/make_diff.py", "docs/papers/ferry/noms_review/make_diff.py"),
    ("DeveloperDocs/reslice.py", "scripts/exp3/reslice.py"),
    ("AppSetup/requirements_core.txt", "setup/requirements_core.txt"),
    ("Applications/x.py", "Applications/x.py"),
    ("results/exp5/a.csv", "results/exp5/a.csv"),
]


def test_to_new_maps_prefixes():
    for old, new in SAMPLES:
        assert mapping.to_new(old) == new
        assert mapping.to_old(new) == old


def test_to_new_uses_longest_prefix_and_whole_segments():
    assert mapping.to_new("DeveloperDocs/architecture review/rl-decision-memo/a.md") == \
        "docs/hermes/architecture/rl_decision_memo/a.md"
    assert mapping.to_new("DeveloperDocs/architecture review/build.py") == \
        "docs/overview/review_tooling/build.py"
    assert mapping.to_new("DeveloperDocs/Codebase Review/S-01_Link_Deserialization.md") == \
        "docs/hermes/code_review/S-01_Link_Deserialization.md"
    assert mapping.to_new("DeveloperDocs/Codebase Review/00_Critical_Problem_Areas.md") == \
        "docs/overview/00_Critical_Problem_Areas.md"
    assert mapping.to_new("App") == "hfl_nids/App"
    assert mapping.to_new("ModelArchiveOld/x.h5") == "ModelArchiveOld/x.h5"
    assert mapping.to_new("../datasets/CICIOT2023") == "../datasets/CICIOT2023"
    assert mapping.to_new(mapping.to_new("Config/a.py")) == "hfl_nids/Config/a.py"


def test_overview_files_have_their_own_rows_so_to_old_is_unambiguous():
    for old, new in [
        ("DeveloperDocs/Codebase Review/00_Critical_Problem_Areas.md", "docs/overview/00_Critical_Problem_Areas.md"),
        ("DeveloperDocs/architecture documents/System_Architecture_Overview.html",
         "docs/overview/System_Architecture_Overview.html"),
        ("DeveloperDocs/Codebase Review/01_Refactoring_Strategy.md", "docs/overview/01_Refactoring_Strategy.md"),
    ]:
        assert mapping.to_new(old) == new
        assert mapping.to_old(new) == old
    assert mapping.to_new("DeveloperDocs/architecture documents/other.md") == "docs/overview/other.md"


def test_no_new_path_starts_with_an_old_top_folder():
    for _old, new in mapping.MOVES:
        assert new.split("/")[0] not in mapping.OLD_TOP


def test_protected_globs_name_the_never_edited_files():
    assert "results/**" in mapping.PROTECTED
    assert "experiments/planner_optimality/bounds.py" in mapping.PROTECTED
    assert "experiments/planner_optimality/phase5_report.py" not in mapping.PROTECTED
    assert "hermes/scheduler/selector/ddqn.py" in mapping.PROTECTED
    assert "hermes/scheduler/selector/pair_q.py" not in mapping.PROTECTED


# ------------------------------------------------------------- paths audit

DATASET = "D = '../../../../datasets/CICIOT2023'\n"


def test_cwd_literal_leaving_the_app_needs_one_more_level(tmp_path):
    old = old_tree(tmp_path, {"Config/DatasetConfig/x.py": DATASET})
    before = paths_audit.audit(old)
    assert targets(before, "cwd") == ["../datasets/CICIOT2023"]

    new = new_tree(tmp_path, {"hfl_nids/Config/DatasetConfig/x.py": DATASET})
    after = paths_audit.audit(new)
    assert targets(after, "cwd") == ["datasets/CICIOT2023"]
    problems = paths_audit.compare(before, after)
    assert len(problems) == 1
    assert "hfl_nids/Config/DatasetConfig/x.py" in problems[0]

    fixed = new_tree(tmp_path / "fixed", {
        "hfl_nids/Config/DatasetConfig/x.py": "D = '../../../../../datasets/CICIOT2023'\n"})
    assert paths_audit.compare(before, paths_audit.audit(fixed)) == []


def test_cwd_literal_inside_the_app_is_left_alone(tmp_path):
    src = "M = '../../../ModelArchive/m.h5'\n"
    before = paths_audit.audit(old_tree(tmp_path, {"Config/DatasetConfig/x.py": src}))
    after = paths_audit.audit(new_tree(tmp_path, {"hfl_nids/Config/DatasetConfig/x.py": src}))
    assert targets(before, "cwd") == ["hfl_nids/ModelArchive/m.h5"]
    assert targets(after, "cwd") == ["hfl_nids/ModelArchive/m.h5"]
    assert paths_audit.compare(before, after) == []


def test_fstring_leading_constant_is_the_literal(tmp_path):
    src = "def f(state):\n    return f'../results/binary/{state}/a.jpg'\n"
    recs = paths_audit.audit(old_tree(tmp_path, {"Config/DatasetConfig/x.py": src}))
    assert [r.literal for r in recs if r.kind == "cwd"] == ["../results/binary/"]
    assert targets(recs, "cwd") == ["hfl_nids/App/TrainingApp/results/binary"]


def test_plain_dots_and_docstrings_are_not_paths(tmp_path):
    src = '"""Run from ../../ please."""\nprint("loading...")\nx = "a..b"\n'
    recs = paths_audit.audit(old_tree(tmp_path, {"Config/DatasetConfig/x.py": src}))
    assert recs == []


def test_paths_far_outside_the_repo_keep_their_depth(tmp_path):
    rel_old = "Config/ModelTrainingConfig/ClientModelTrainingConfig/HFLClientModelTrainingConfig/NIDS/NIDSModelClientConfig.py"
    rel_new = "hfl_nids/" + rel_old
    line = "import os, sys\nsys.path.append(os.path.abspath('{}'))\n"
    before = paths_audit.audit(old_tree(tmp_path, {rel_old: line.format("../../../../../..")}))
    assert targets(before, "syspath") == ["../../.."]

    same = paths_audit.audit(new_tree(tmp_path, {rel_new: line.format("../../../../../..")}))
    assert targets(same, "syspath") == ["../.."]
    assert len(paths_audit.compare(before, same)) == 1

    fixed = paths_audit.audit(new_tree(tmp_path / "fixed", {rel_new: line.format("../../../../../../..")}))
    assert paths_audit.compare(before, fixed) == []


def test_training_programs_still_reach_hermes(tmp_path):
    src = "import os, sys\nsys.path.append(os.path.abspath('../../..'))\n"
    old_dirs = ["App", "Config", "hermes", "experiments"]
    before = paths_audit.audit(old_tree(tmp_path, {f"{CLIENT}/TrainingClient.py": src}, old_dirs))
    assert before[0].provides == ("App", "Config", "experiments", "hermes")

    new_dirs = ["hfl_nids/App", "hfl_nids/Config", "hermes", "experiments"]
    only = paths_audit.audit(new_tree(tmp_path, {f"{NEW_CLIENT}/TrainingClient.py": src}, new_dirs))
    problems = paths_audit.compare(before, only)
    assert len(problems) == 1 and "hermes" in problems[0]

    both_src = src + "sys.path.append(os.path.abspath('../../../..'))\n"
    both = paths_audit.audit(new_tree(tmp_path / "b", {f"{NEW_CLIENT}/TrainingClient.py": both_src}, new_dirs))
    assert paths_audit.compare(before, both) == []


def test_file_depth_lookup_is_checked(tmp_path):
    src = "from pathlib import Path\nHERE = Path(__file__).resolve().parent\nROOT = HERE.parents[1]\n"
    old = old_tree(tmp_path, {"DeveloperDocs/paper/assemble.py": src})
    before = paths_audit.audit(old)
    assert targets(before, "file") == [".", "docs/papers/ferry"]

    new = new_tree(tmp_path, {"docs/papers/ferry/assemble.py": src})
    problems = paths_audit.compare(before, paths_audit.audit(new))
    assert len(problems) == 1 and "docs/papers/ferry/assemble.py" in problems[0]

    fixed = new_tree(tmp_path / "f", {
        "docs/papers/ferry/assemble.py": src.replace("parents[1]", "parents[2]")})
    assert paths_audit.compare(before, paths_audit.audit(fixed)) == []


def test_named_doc_folders_are_followed(tmp_path):
    old_src = textwrap.dedent('''
        from pathlib import Path
        REPO = Path(__file__).resolve().parents[2]
        ARCH = REPO / "DeveloperDocs" / "architecture documents"
    ''')
    before = paths_audit.audit(old_tree(tmp_path, {"DeveloperDocs/architecture review/r.py": old_src}))
    assert targets(before, "file") == [".", "docs/overview"]

    new = new_tree(tmp_path, {"docs/overview/review_tooling/r.py": old_src})
    assert len(paths_audit.compare(before, paths_audit.audit(new))) >= 1

    new_src = old_src.replace("parents[2]", "parents[3]").replace(
        '"DeveloperDocs" / "architecture documents"', '"docs" / "overview"')
    fixed = new_tree(tmp_path / "f", {"docs/overview/review_tooling/r.py": new_src})
    assert paths_audit.compare(before, paths_audit.audit(fixed)) == []


def test_dirname_chains_and_join_tails_are_followed(tmp_path):
    src = textwrap.dedent('''
        import os
        current_file_dir = os.path.dirname(os.path.abspath(__file__))
        root = os.path.abspath(os.path.join(current_file_dir, '..', '..', '..'))
        archive = os.path.join(root, 'ModelArchive')
    ''')
    recs = paths_audit.audit(old_tree(tmp_path, {"Config/ModelTrainingConfig/NIDS/c.py": src}))
    assert targets(recs, "cwd") == []  # the '..' pieces belong to the __file__ chain
    assert targets(recs, "file") == sorted([
        "hfl_nids/Config/ModelTrainingConfig/NIDS", ".", "hfl_nids/ModelArchive"])


def test_unrecognised_file_use_is_unresolved_and_syntax_errors_do_not_crash(tmp_path):
    files = {
        "Config/a.py": "import os\nprint(os.path.basename(__file__))\n",
        "Config/py2.py": "print 'hello'\n",
    }
    recs = paths_audit.audit(old_tree(tmp_path, files))
    unresolved = [r for r in recs if r.kind == "unresolved"]
    assert len(unresolved) == 2
    bad = [r for r in unresolved if r.file.endswith("py2.py")]
    assert bad[0].literal == "<syntax error>" and bad[0].line == 0
    assert paths_audit.compare(recs, recs) == []


def test_only_files_under_the_old_top_folders_are_audited(tmp_path):
    files = {"hermes/x.py": "D = '../x'\n", "Config/y.py": "D = '../x'\n"}
    recs = paths_audit.audit(old_tree(tmp_path, files))
    assert {r.file for r in recs} == {"hfl_nids/Config/y.py"}


def test_exists_is_checked_only_when_real(tmp_path):
    old_tree(tmp_path, {"Config/DatasetConfig/x.py": DATASET})
    (tmp_path / "datasets" / "CICIOT2023").mkdir(parents=True)
    # the audited "repo" is old/, so ../datasets is a sibling of it
    (tmp_path / "old").rename(tmp_path / "repo")
    repo = tmp_path / "repo"
    assert paths_audit.audit(repo)[0].exists is None
    assert paths_audit.audit(repo, real=True)[0].exists is True

    missing = paths_audit.audit(repo, real=True)
    gone = [paths_audit.PathRecord(r.file, r.line, r.kind, r.literal, r.target, False) for r in missing]
    assert any("exists" in p for p in paths_audit.compare(missing, gone))
    assert paths_audit.compare(gone, missing) == []


def test_the_check_package_itself_is_not_audited(tmp_path):
    pkg = "docs/overview/review_tooling/reorg_checks/tool.py"
    other = "docs/overview/review_tooling/build.py"
    tree = new_tree(tmp_path, {pkg: "X = '../x'\n", other: "X = '../x'\n"})
    assert {r.file for r in paths_audit.audit(tree)} == {other}


def test_paths_records_survive_a_json_round_trip(tmp_path):
    recs = paths_audit.audit(old_tree(tmp_path, {"Config/DatasetConfig/x.py": DATASET}))
    out = tmp_path / "p.json"
    paths_audit.dump(recs, out)
    assert paths_audit.load(out) == recs


# ---------------------------------------------------------------- astcheck

def test_same_ast_ignores_comments_and_docstrings():
    a = '"""Module doc."""\n# a comment\nP = "DeveloperDocs/x"\n\ndef f():\n    """doc"""\n    return 1\n'
    b = 'P = "DeveloperDocs/x"  # moved\n\ndef f():\n    return 1\n'
    assert astcheck.same_ast(a, b) is True
    assert astcheck.same_ast(a, b.replace("DeveloperDocs/x", "docs/x")) is False
    assert astcheck.same_ast("print 'x'\n", "print 'x'\n") is True
    assert astcheck.same_ast("print 'x'\n", "print 'y'\n") is False


def git(repo, *args):
    return subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True, text=True).stdout


def test_check_branch_flags_edits_that_are_not_listed(tmp_path):
    repo = tmp_path / "r"
    repo.mkdir()
    git(repo, "init", "-q")
    git(repo, "config", "user.email", "t@example.com")
    git(repo, "config", "user.name", "t")
    (repo / "App").mkdir()
    body = "".join(f"V{i} = {i}\n" for i in range(12))
    (repo / "App" / "a.py").write_text('"""d"""\n' + body, encoding="utf-8")
    (repo / "App" / "b.py").write_text(body, encoding="utf-8")
    (repo / "App" / "c.py").write_text(body, encoding="utf-8")
    git(repo, "add", ".")
    git(repo, "commit", "-qm", "base")
    git(repo, "mv", "App", "hfl_nids")
    (repo / "hfl_nids" / "a.py").write_text("# only a comment changed\n" + body, encoding="utf-8")
    (repo / "hfl_nids" / "b.py").write_text(body.replace("V3 = 3", "V3 = 33"), encoding="utf-8")
    (repo / "hfl_nids" / "c.py").write_text(body.replace("V5 = 5", "V5 = 55"), encoding="utf-8")
    git(repo, "add", "-A")
    git(repo, "commit", "-qm", "move")

    problems = astcheck.check_branch(repo, "HEAD~1", "HEAD", {"hfl_nids/c.py"})
    assert len(problems) == 1 and "hfl_nids/b.py" in problems[0]
    assert astcheck.check_branch(repo, "HEAD~1", "HEAD", {"hfl_nids/b.py", "hfl_nids/c.py"}) == []


# ------------------------------------------------------------------- junit

def xml(*cases):
    body = "".join(cases)
    return f'<?xml version="1.0"?><testsuites><testsuite name="pytest">{body}</testsuite></testsuites>'


def case(cls, name, outcome="passed"):
    inner = {"passed": "", "failed": "<failure message='x'/>", "error": "<error message='x'/>",
             "skipped": "<skipped message='x'/>"}[outcome]
    return f'<testcase classname="{cls}" name="{name}">{inner}</testcase>'


def test_junit_outcomes_read_each_kind(tmp_path):
    p = tmp_path / "r.xml"
    p.write_text(xml(case("t.a", "p"), case("t.a", "f", "failed"), case("t.a", "e", "error"),
                     case("t.a", "s", "skipped")), encoding="utf-8")
    assert junit.outcomes(p) == {
        "t.a::p": "passed", "t.a::f": "failed", "t.a::e": "error", "t.a::s": "skipped"}


def test_junit_compare_flags_changed_outcome():
    before = {"t.a::x": "passed", "t.a::y": "passed"}
    after = {"t.a::x": "failed", "t.a::y": "passed", "t.a::new": "failed"}
    assert len(junit.compare(before, after)) == 1
    assert junit.compare(before, after, flaky=frozenset({"t.a::x"})) == []
    assert junit.compare(before, {"t.a::x": "passed", "t.a::y": "passed", "t.a::new": "error"}) == []


def test_junit_compare_reports_lost_ids_unless_the_whole_test_file_went():
    before = {"tests.unit.test_a.T::x": "passed", "tests.unit.test_b::y": "passed"}
    lost = junit.compare(before, {"tests.unit.test_a.T::z": "passed"})
    assert len(lost) == 1 and "tests.unit.test_a.T::x" in lost[0]


def test_junit_summary_lists_bad_ids(tmp_path, capsys):
    p = tmp_path / "r.xml"
    p.write_text(xml(case("t.a", "p"), case("t.a", "f", "failed"), case("t.a", "s", "skipped"),
                     case("t.a", "e", "error")), encoding="utf-8")
    assert cli_main(["junit", "--summary", str(p)]) == 0
    assert capsys.readouterr().out.splitlines() == [
        "error t.a::e", "failed t.a::f", "skipped t.a::s"]


# ------------------------------------------------------------------- smoke

def test_smoke_records_usage_banner_and_stops_a_serving_run(tmp_path, monkeypatch):
    prog = "App/TrainingApp/Client/TrainingClient.py"
    tree = make_tree(tmp_path / "t", {prog: '''
        import sys, time
        if "--help" in sys.argv:
            print("usage: TrainingClient.py [-h]")
            raise SystemExit(0)
        if "--mode" in sys.argv:
            print("MODE=hermes; ClientMission ready", flush=True)
            time.sleep(60)
        import Config
    '''})
    bad = "App/InferenceApp/Detection/d.py"
    make_tree(tree, {bad: "import Config\n"})
    monkeypatch.setattr(smoke, "PROGRAMS", (
        (prog, ("--help",)), (prog, ("--mode", "hermes")), (bad, ())))
    res = smoke.run(tree, timeout_s=30)
    helped = res["hfl_nids/" + prog + " --help"]
    served = res["hfl_nids/" + prog + " --mode hermes"]
    failed = res["hfl_nids/" + bad]
    assert helped["returncode"] == 0 and helped["banner"].startswith("usage:") and helped["killed"] is None
    assert served["banner"].startswith("MODE=hermes") and served["killed"] == "banner"
    assert failed["returncode"] != 0 and failed["killed"] is None
    assert failed["error"] == "ModuleNotFoundError: No module named 'Config'"


def test_smoke_timeout_keeps_the_output_read_so_far(tmp_path, monkeypatch):
    prog = "App/TrainingApp/Client/TrainingClient.py"
    tree = make_tree(tmp_path / "t", {prog: "import time\nprint('hello', flush=True)\ntime.sleep(60)\n"})
    monkeypatch.setattr(smoke, "PROGRAMS", ((prog, ("--mode", "hermes")),))
    res = smoke.run(tree, timeout_s=2)
    (only,) = res.values()
    assert only["killed"] == "timeout" and only["banner"] is None


def test_smoke_runs_the_program_at_its_new_home_when_it_has_moved(tmp_path, monkeypatch):
    prog = "App/TrainingApp/Client/TrainingClient.py"
    tree = make_tree(tmp_path / "t", {"hfl_nids/" + prog: "print('usage: moved')\n"})
    monkeypatch.setattr(smoke, "PROGRAMS", ((prog, ("--help",)),))
    res = smoke.run(tree)
    assert list(res) == ["hfl_nids/" + prog + " --help"]
    assert res["hfl_nids/" + prog + " --help"]["banner"] == "usage: moved"


PROBE_SRC = """
import os, sys
sys.path.append(os.path.abspath('../../..'))
from Config.x import y
import hermes.z
"""


def probe_tree(root, client, config, extra=""):
    files = {f"{client}/TrainingClient.py": PROBE_SRC + extra, f"{config}/x.py": "y = 1\n",
             "hermes/__init__.py": "", "hermes/z.py": "z = 1\n"}
    return make_tree(root, files)


def test_import_probe_finds_modules_per_route_and_catches_a_lost_hermes(tmp_path, monkeypatch):
    prog = "App/TrainingApp/Client/TrainingClient.py"
    monkeypatch.setattr(smoke, "PROGRAMS", ((prog, ("--help",)),))
    old = probe_tree(tmp_path / "old", "App/TrainingApp/Client", "Config")
    before = {"imports": smoke.probe_imports(old)}
    key = "hfl_nids/" + prog
    assert before["imports"][key]["no_pythonpath"] == {
        "Config.x": "hfl_nids/Config/x.py", "hermes.z": "hermes/z.py"}

    new = probe_tree(tmp_path / "new", "hfl_nids/App/TrainingApp/Client", "hfl_nids/Config")
    after = {"imports": smoke.probe_imports(new)}
    problems = smoke.compare(before, after)
    assert len(problems) == 1 and "hermes.z" in problems[0] and "no_pythonpath" in problems[0]
    # the documented PYTHONPATH route still finds everything
    assert after["imports"][key]["documented_pythonpath"] == before["imports"][key]["documented_pythonpath"]

    fixed = probe_tree(tmp_path / "fixed", "hfl_nids/App/TrainingApp/Client", "hfl_nids/Config",
                       "sys.path.append(os.path.abspath('../../../..'))\n")
    assert smoke.compare(before, {"imports": smoke.probe_imports(fixed)}) == []


def test_smoke_program_list_is_the_nine_nids_programs():
    assert len(smoke.PROGRAMS) == 9
    assert all(p.startswith("App/") for p, _ in smoke.PROGRAMS)


# --------------------------------------------------------------------- cli

def test_coverage_lists_files_the_map_has_no_home_for(tmp_path, capsys):
    tree = tmp_path / "t"
    tree.mkdir()
    git(tree, "init", "-q")
    for rel in ["App/a.py", "DeveloperDocs/unknown_notes.md", "DeveloperDocs/reslice.py", "hermes/h.py"]:
        p = tree / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("x\n", encoding="utf-8")
    git(tree, "add", ".")
    assert cli_main(["coverage", "--tree", str(tree)]) == 1
    out = capsys.readouterr().out
    assert "DeveloperDocs/unknown_notes.md" in out and "App/a.py" not in out
    assert cli_main(["coverage", "--tree", str(tree), "--after"]) == 1
    assert "DeveloperDocs/reslice.py" in capsys.readouterr().out


def test_paths_cli_writes_then_compares(tmp_path):
    tree = old_tree(tmp_path, {"Config/DatasetConfig/x.py": DATASET})
    out = tmp_path / "p.json"
    assert cli_main(["paths", "--tree", str(tree), "--out", str(out)]) == 0
    assert cli_main(["paths", "--before", str(out), "--after", str(out)]) == 0
    new = new_tree(tmp_path, {"hfl_nids/Config/DatasetConfig/x.py": DATASET})
    out2 = tmp_path / "p2.json"
    assert cli_main(["paths", "--tree", str(new), "--out", str(out2)]) == 0
    assert cli_main(["paths", "--before", str(out), "--after", str(out2)]) == 1


# ------------------------------------------------------------------- links

RUNBOOK = "HERMES_Operations_Runbook.md"


def link_trees(tmp_path, new_link):
    old = make_tree(tmp_path / "old", {f"DeveloperDocs/{RUNBOOK}": "See [x](../App/x.py).\n",
                                       "App/x.py": "x = 1\n"})
    new = make_tree(tmp_path / "new", {f"docs/hermes/{RUNBOOK}": f"See [x]({new_link}).\n",
                                       "hfl_nids/App/x.py": "x = 1\n"})
    return old, new


def test_links_flag_a_link_broken_by_the_move(tmp_path):
    old, new = link_trees(tmp_path, "../App/x.py")
    before = links.collect(old)
    assert [(r.file, r.target, r.ok) for r in before] == \
        [(f"docs/hermes/{RUNBOOK}", "hfl_nids/App/x.py", True)]
    assert len(links.compare(before, links.collect(new))) == 1
    old2, fixed = link_trees(tmp_path / "b", "../../hfl_nids/App/x.py")
    assert links.compare(links.collect(old2), links.collect(fixed)) == []


def test_links_collect_skips_schemes_anchors_and_recorded_folders_and_reads_html(tmp_path):
    tree = make_tree(tmp_path / "t", {
        "docs/a.md": "[w](https://x.org) [m](mailto:a@b) [h](#top) [r](/abs) ![i](img%20one.png#p)\n"
                     "[s](sub/b.md?v=1) [gone](nope.md)\n",
        "docs/img one.png": "x", "docs/sub/b.md": "b\n",
        "docs/p.html": '<a href="sub/b.md">b</a> <img src=\'img one.png\'>',
        "results/r.md": "[z](missing.md)\n",
        "FlightFramework/f.md": "[z](missing.md)\n"})
    got = sorted((r.file, r.target, r.ok) for r in links.collect(tree))
    assert got == [("docs/a.md", "docs/img one.png", True), ("docs/a.md", "docs/nope.md", False),
                   ("docs/a.md", "docs/sub/b.md", True), ("docs/p.html", "docs/img one.png", True),
                   ("docs/p.html", "docs/sub/b.md", True)]


def test_links_compare_flags_new_breakage_but_not_old(tmp_path):
    rec = lambda ok, t="t.md": links.LinkRecord("a.md", "t.md", t, ok)  # noqa: E731
    assert links.compare([rec(False)], [rec(False)]) == []
    assert len(links.compare([], [rec(False)])) == 1
    assert len(links.compare([rec(True)], [])) == 1


def test_links_compare_keeps_already_broken_links_quiet_when_the_doc_moves(tmp_path):
    old = make_tree(tmp_path / "old", {"DeveloperDocs/HERMES_Operations_Runbook.md": "[a](hermes/m.py:104) [b](../Config/x.py:214)\n"})
    moved = make_tree(tmp_path / "moved", {"docs/hermes/HERMES_Operations_Runbook.md": "[a](hermes/m.py:104) [b](../Config/x.py:214)\n"})
    rewritten = make_tree(tmp_path / "rw", {"docs/hermes/HERMES_Operations_Runbook.md": "[a](hermes/m.py:104) [b](../../hfl_nids/Config/x.py:214)\n"})
    before = links.collect(old)
    assert [r.ok for r in before] == [False, False]
    assert links.compare(before, links.collect(moved)) == []  # raw kept, target changed
    assert links.compare(before, links.collect(rewritten)) == []  # raw rewritten, target kept
    # a link that worked and now breaks, and a brand-new broken link, are still reported
    good = make_tree(tmp_path / "g", {"DeveloperDocs/HERMES_Operations_Runbook.md": "[a](t.md)\n", "DeveloperDocs/t.md": "t\n"})
    lost = make_tree(tmp_path / "l", {"docs/hermes/HERMES_Operations_Runbook.md": "[a](t.md)\n"})
    assert len(links.compare(links.collect(good), links.collect(lost))) == 1
    fresh = make_tree(tmp_path / "f", {"docs/hermes/HERMES_Operations_Runbook.md": "[a](hermes/m.py:104) [b](../Config/x.py:214) [c](new.md)\n"})
    assert len(links.compare(before, links.collect(fresh))) == 1


def test_links_cli_round_trip(tmp_path):
    tree = make_tree(tmp_path / "t", {"a.md": "[b](b.md)\n", "b.md": "b\n"})
    out = tmp_path / "l.json"
    assert cli_main(["links", "--tree", str(tree), "--out", str(out)]) == 0
    assert cli_main(["links", "--before", str(out), "--after", str(out)]) == 0


MENTION = "see `DeveloperDocs/x.md` and App/y.py\n"


def test_old_mentions_respect_allowed(tmp_path):
    tree = make_tree(tmp_path / "t", {"results/r.md": MENTION, "docs/x.md": MENTION})
    hits = links.old_mentions(tree, ("results/**",))
    assert [h.split(":")[0] for h in hits] == ["docs/x.md"]
    assert hits[0].startswith("docs/x.md:1: ")
    assert len(links.old_mentions(tree, ())) == 2


def test_old_mentions_skip_the_package_its_test_and_hfl_nids_matches(tmp_path):
    tree = make_tree(tmp_path / "t", {
        "docs/overview/review_tooling/reorg_checks/mapping.py": MENTION,
        "tests/unit/test_reorg_checks.py": MENTION,
        "docs/ok.md": "hfl_nids/App/x.py and hfl_nids/ModelArchive/ and MyApp/ and AppSetup\n",
        "docs/bad.md": "(Config/a.py) \"Analysis/b\" '../App/c' ModelArchive/m.h5\n"})
    assert sorted(h.split(":")[0] for h in links.old_mentions(tree, ())) == ["docs/bad.md"]


def test_old_mentions_see_paths_right_after_an_html_tag(tmp_path):
    tree = make_tree(tmp_path / "t", {
        "docs/a.html": "<p><code>Config/SessionConfig/x.py</code></p>\n",
        "docs/b.html": "<td>App/TrainingApp</td> <i>Analysis/z</i>\n",
        "docs/ok.html": "<code>hfl_nids/Config/x.py</code> <b>MyApp/</b>\n"})
    assert sorted(h.split(":")[0] for h in links.old_mentions(tree, ())) == ["docs/a.html", "docs/b.html"]


# ----------------------------------------------------------------- leftovers

def init_repo(path):
    path.mkdir(parents=True)
    git(path, "init", "-q")
    git(path, "config", "user.email", "t@example.com")
    git(path, "config", "user.name", "t")
    return path


def test_leftovers_lists_untracked_and_ignored(tmp_path):
    repo = init_repo(tmp_path / "r")
    (repo / ".gitignore").write_text("__pycache__/\n", encoding="utf-8")
    git(repo, "add", ".gitignore")
    git(repo, "commit", "-qm", "base")
    (repo / "ModelArchive").mkdir()
    (repo / "ModelArchive" / "m.h5").write_text("x", encoding="utf-8")
    (repo / "App" / "a" / "__pycache__").mkdir(parents=True)
    for n in ("x.pyc", "y.pyc"):
        (repo / "App" / "a" / "__pycache__" / n).write_text("x", encoding="utf-8")
    (repo / "notes.txt").write_text("x", encoding="utf-8")
    rows = leftovers.report(repo)
    assert ("ModelArchive/m.h5", "hfl_nids/ModelArchive/m.h5") in rows
    assert [r for r in rows if r[1] == "<delete>"] == [("App/a/__pycache__/", "<delete>")]
    assert len(rows) == 2


# ------------------------------------------------------------------- history

BODY = "".join(f"V{i} = {i}\n" for i in range(12))


def history_repo(tmp_path, move):
    repo = init_repo(tmp_path / "r")
    (repo / "App").mkdir()
    (repo / "App" / "a.py").write_text(BODY, encoding="utf-8")
    git(repo, "add", ".")
    git(repo, "commit", "-qm", "base")
    move(repo)
    git(repo, "add", "-A")
    git(repo, "commit", "-qm", "move")
    return repo


def test_history_flags_a_move_to_the_wrong_place(tmp_path):
    def wrong(repo):
        (repo / "hfl_nids").mkdir()
        git(repo, "mv", "App/a.py", "hfl_nids/a.py")
    problems = history.check_commit(history_repo(tmp_path / "w", wrong), "HEAD", set(), set())
    assert len(problems) == 1 and "hfl_nids/App/a.py" in problems[0]

    def right(repo):
        (repo / "hfl_nids").mkdir()
        git(repo, "mv", "App", "hfl_nids/App")
    assert history.check_commit(history_repo(tmp_path / "r", right), "HEAD", set(), set()) == []


def test_history_flags_deletes_additions_and_unlisted_edits(tmp_path):
    def edits(repo):
        (repo / "hfl_nids").mkdir()
        git(repo, "mv", "App", "hfl_nids/App")
        (repo / "hfl_nids" / "App" / "a.py").write_text(BODY + "B = 2\n", encoding="utf-8")
        (repo / "new.txt").write_text("n", encoding="utf-8")
    repo = history_repo(tmp_path, edits)
    got = history.check_commit(repo, "HEAD", set(), set())
    assert len(got) == 2 and any("new.txt" in g for g in got) and any("a.py" in g for g in got)
    assert history.check_commit(repo, "HEAD", {"hfl_nids/App/a.py"}, {"new.txt"}) == []


def test_history_allows_identical_files_that_git_paired_across_each_other(tmp_path):
    repo = init_repo(tmp_path / "r")
    for d in ("App", "Config"):
        (repo / d).mkdir()
        (repo / d / "__init__.py").write_text("", encoding="utf-8")
    git(repo, "add", ".")
    git(repo, "commit", "-qm", "base")
    (repo / "hfl_nids").mkdir()
    git(repo, "mv", "App", "hfl_nids/App")
    git(repo, "mv", "Config", "hfl_nids/Config")
    git(repo, "add", "-A")
    git(repo, "commit", "-qm", "move")
    assert history.check_commit(repo, "HEAD", set(), set()) == []


def test_history_cli_reads_added_and_code_edits(tmp_path, capsys):
    def add(repo):
        (repo / "z.txt").write_text("z", encoding="utf-8")
    repo = history_repo(tmp_path, add)
    empty = tmp_path / "none.txt"
    empty.write_text("", encoding="utf-8")
    assert cli_main(["history", "--repo", str(repo), "--commit", "HEAD", "--code-edits", str(empty)]) == 1
    assert "A z.txt" in capsys.readouterr().out
    assert cli_main(["history", "--repo", str(repo), "--commit", "HEAD", "--code-edits", str(empty),
                     "--added", "z.txt"]) == 0

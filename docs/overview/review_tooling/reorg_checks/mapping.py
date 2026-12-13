"""The old-to-new path map for the repository reorganization.

Paths are repo-relative, POSIX style, with no trailing slash. ``to_new`` and
``to_old`` use the longest matching prefix and match whole path segments, so
``Applications/x`` is never read as ``App/...``.
"""
from __future__ import annotations

_DEV = "DeveloperDocs"

# Folder-level moves, most specific first.
_FOLDER_MOVES: tuple[tuple[str, str], ...] = (
    (f"{_DEV}/architecture review/rl-decision-memo", "docs/hermes/architecture/rl_decision_memo"),
    (f"{_DEV}/architecture review", "docs/overview/review_tooling"),
    (f"{_DEV}/architecture documents/Hermes", "docs/hermes/architecture"),
    (f"{_DEV}/architecture documents/HIFins", "docs/hfl_nids/architecture"),
    (f"{_DEV}/architecture documents", "docs/overview"),
    (f"{_DEV}/Codebase Review/Hermes", "docs/hermes/code_review"),
    (f"{_DEV}/Codebase Review/HIFINS", "docs/hfl_nids/code_review"),
    (f"{_DEV}/Codebase Review/S-01_Link_Deserialization.md",
     "docs/hermes/code_review/S-01_Link_Deserialization.md"),
    (f"{_DEV}/Codebase Review", "docs/overview"),
    (f"{_DEV}/Comparative Analysis", "docs/hermes/comparisons"),
    (f"{_DEV}/Joint RL Methods", "docs/hermes/joint_rl_methods"),
    (f"{_DEV}/figures", "docs/experiments/exp1/figures"),
    (f"{_DEV}/planner_optimality", "docs/experiments/planner_optimality"),
    (f"{_DEV}/paper", "docs/papers/ferry"),
    ("App", "hfl_nids/App"),
    ("Config", "hfl_nids/Config"),
    ("Analysis", "hfl_nids/Analysis"),
    ("ModelArchive", "hfl_nids/ModelArchive"),
    ("AppSetup", "setup"),
    ("FlightFramework", "third_party/flight"),
    ("Presentation Documents", "docs/presentations"),
)

# Top-level DeveloperDocs files: destination folder -> file names.
_FILE_MOVES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("docs/hermes", (
        "HERMES_FL_Scheduler_Design.md", "HERMES_FL_Scheduler_Implementation_Plan.md",
        "HERMES_Configuration_Reference.md", "HERMES_Operations_Runbook.md",
        "HERMES_Scheduler_Freeze.md", "HERMES_PreRerun_Checklist.md")),
    ("docs/hermes/joint_rl_methods", ("HERMES_Joint_RL_Methods.md",)),
    ("docs/hermes/ferry", (
        "FeRRy_Build_Plan.html", "FeRRy_Learned_Pair_Score.html",
        "FeRRy_DDIL_Robustness_Plan.md", "FeRRy_DDIL_Unified_Plan.md")),
    ("docs/hfl_nids/gan_training", (
        "ACGAN_Additional_Training_Flaws_Analysis.md", "ACGAN_Discriminator_Freezing_Analysis.md",
        "ACGAN_Mode_Collapse_Fix_Implementation_Plan.md", "GAN_Training_Mode_Collapse_Analysis.md",
        "Validity_Training_NaN_Issue_Analysis_And_Solutions.md")),
    ("docs/hfl_nids/gan_training/working_notes", (
        "ac-gan arch.md", "ac-gan batch processing.md", "ac-gan fix todo.md",
        "ac-gan improvements 2.md", "gan model architecture and freezing fix todo.txt",
        "gan-production-statndards-need-to-add.txt", "Saved Batch processing code snippet.md")),
    ("docs/hfl_nids/gan_training/training_logs", ("ac-gan output 2.txt", "trainingOutput.txt")),
    ("docs/experiments", ("HERMES_Experiments_Implementation_Plan.md",)),
    ("docs/experiments/exp1", ("Experiment_1_Run_Guide.md",)),
    ("docs/experiments/exp3", ("Experiment_3_Run_Guide.md", "Exp3_Future_Energy_Models.md")),
    ("docs/experiments/exp4", (
        "Experiment_4_Run_Guide.md", "HERMES_Experiment4_Integrated_Design_and_Plan.html",
        "HERMES_Experiment4_Methodology_and_Implementation.md",
        "HERMES_Experiment4_Jittery_Methodology.md", "HERMES_Experiment4_L1_RF_Layer.md",
        "HERMES_Experiment4_L2_Scheduling_Layer.md", "HERMES_Matrix_Results.md",
        "HERMES_SOTA_Comparison_Design.md", "HERMES_SOTA_Results.md")),
    ("docs/experiments/exp5", (
        "Experiment_5_Energy_and_Budget_Findings.md", "Experiment_5_Loss_Probes_Plan.md",
        "Experiment_5_Per_Transfer_Band_Plan.md", "Experiment_5_RL_Calibration_Findings.md",
        "Experiment_5_Readiness.md", "Experiment_5_Remaining_Runs.md",
        "Experiment_5_Reproducibility_Guide.md", "HERMES_SOTA_Baseline_Candidates.md")),
    ("docs/papers/hermes_sec26", (
        "SEC26_Code_Audit.md", "SEC26_Rebuttal_Draft.md", "HERMES_Holistic_Paper_Revision_Plan.html")),
    ("docs/papers/ferry", ("HERMES_Related_Work_Notes.md",)),
    ("scripts/exp4", ("exp4_analysis.py", "exp4_figure.py", "exp4_figure_layer1.py")),
    ("scripts/exp3", ("reslice.py", "reslice2.py")),
    # Task 0 step 3 decides whether this file is kept; if it is removed, drop this row.
    ("docs/notes", ("VR Education.md",)),
)

# Files that land directly in docs/overview; file-level rows make to_old unambiguous for them.
_OVERVIEW_FILES = tuple(
    (f"{_DEV}/{folder}/{stem}.{ext}", f"docs/overview/{stem}.{ext}")
    for folder, stem in (("architecture documents", "System_Architecture_Overview"),
                         ("Codebase Review", "00_Critical_Problem_Areas"),
                         ("Codebase Review", "01_Refactoring_Strategy"))
    for ext in ("md", "html"))

MOVES: tuple[tuple[str, str], ...] = _FOLDER_MOVES + _OVERVIEW_FILES + tuple(
    (f"{_DEV}/{name}", f"{dest}/{name}") for dest, names in _FILE_MOVES for name in names)

# New-layout globs that no commit may edit.
PROTECTED: tuple[str, ...] = (
    "results/**",
    *(f"experiments/planner_optimality/{n}.py" for n in (
        "__init__", "bounds", "exact", "harness", "layouts", "phase4", "phase5",
        "placement", "problem", "reductions", "runs", "tipping", "tricky")),
    *(f"hermes/scheduler/selector/{n}.py" for n in (
        "ddqn", "replay", "features", "target_selector_rl", "selector_train", "sim_env", "__init__")),
    "third_party/flight/**",
)

OLD_TOP: tuple[str, ...] = (
    "App", "Config", "Analysis", "ModelArchive", "AppSetup", "FlightFramework",
    "DeveloperDocs", "Presentation Documents")


def _norm(rel: str) -> str:
    return rel.replace("\\", "/").rstrip("/")


def _swap(rel: str, pairs) -> str:
    rel = _norm(rel)
    best = None
    for src, dst in pairs:
        if rel == src or rel.startswith(src + "/"):
            if best is None or len(src) > len(best[0]):
                best = (src, dst)
    if best is None:
        return rel
    return best[1] + rel[len(best[0]):]


def to_new(rel: str) -> str:
    """Map an old-layout path to its new home; other paths come back unchanged."""
    return _swap(rel, MOVES)


def to_old(rel: str) -> str:
    """Inverse of ``to_new``. A new path inside ``docs/overview`` that has no
    file-level row maps back to ``architecture documents`` (the first entry wins)."""
    return _swap(rel, ((dst, src) for src, dst in MOVES))

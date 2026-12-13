# `docs/` — the documents, by what they belong to

Every document is filed under the application, experiment or paper it belongs to. File names did not change when they moved. The table at the end maps the old paths to the new ones.

| Folder | What is in it |
|---|---|
| [`overview/`](overview/) | The whole repository. [`How_The_Apps_Connect.md`](overview/How_The_Apps_Connect.md) says how the two applications connect. [`System_Architecture_Overview.md`](overview/System_Architecture_Overview.md) is the architecture review's summary. [`00_Critical_Problem_Areas.md`](overview/00_Critical_Problem_Areas.md) and [`01_Refactoring_Strategy.md`](overview/01_Refactoring_Strategy.md) are its findings and plan. [`review_tooling/`](overview/review_tooling/) holds the scripts that build the review's HTML and the repository checks. |
| [`hfl_nids/`](hfl_nids/) | The NIDS application. |
| [`hermes/`](hermes/) | HERMES and FeRRy. |
| [`experiments/`](experiments/) | One folder per study. |
| [`papers/`](papers/) | The paper sources and the review material around them. |
| [`presentations/`](presentations/) | Slide decks. |
| [`notes/`](notes/) | Notes that belong to no application. |

## `hfl_nids/` — the NIDS application

- [`architecture/`](hfl_nids/architecture/): [`HIFINS_Architecture.md`](hfl_nids/architecture/HIFINS_Architecture.md) (HiFINS is the August review's name for this application).
- [`code_review/`](hfl_nids/code_review/): [`HIFINS_Findings_and_Refactoring.md`](hfl_nids/code_review/HIFINS_Findings_and_Refactoring.md) and [`HIFINS_Production_Code.md`](hfl_nids/code_review/HIFINS_Production_Code.md).
- [`gan_training/`](hfl_nids/gan_training/): the AC-GAN and GAN training analyses and fix plans. [`working_notes/`](hfl_nids/gan_training/working_notes/) holds working notes. [`training_logs/`](hfl_nids/gan_training/training_logs/) holds two training outputs.

## `hermes/` — HERMES and FeRRy

- The design, plan, runbook and configuration reference, in [`hermes/`](hermes/): [`HERMES_FL_Scheduler_Design.md`](hermes/HERMES_FL_Scheduler_Design.md), [`HERMES_FL_Scheduler_Implementation_Plan.md`](hermes/HERMES_FL_Scheduler_Implementation_Plan.md), [`HERMES_Operations_Runbook.md`](hermes/HERMES_Operations_Runbook.md), [`HERMES_Configuration_Reference.md`](hermes/HERMES_Configuration_Reference.md). The scheduler freeze and the gate before a re-run sit together: [`HERMES_Scheduler_Freeze.md`](hermes/HERMES_Scheduler_Freeze.md) and [`HERMES_PreRerun_Checklist.md`](hermes/HERMES_PreRerun_Checklist.md).
- [`architecture/`](hermes/architecture/): [`HERMES_Architecture.md`](hermes/architecture/HERMES_Architecture.md) and the [`rl_decision_memo/`](hermes/architecture/rl_decision_memo/).
- [`code_review/`](hermes/code_review/): findings and production-code reviews, and the link deserialization note.
- [`comparisons/`](hermes/comparisons/): [`CEDA_vs_HERMES.md`](hermes/comparisons/CEDA_vs_HERMES.md).
- [`joint_rl_methods/`](hermes/joint_rl_methods/): the joint RL methods write-up, parts 01 to 09, with its own README.
- [`ferry/`](hermes/ferry/): the FeRRy build plan, the learned pair score, and the DDIL plans.

## `experiments/` — one folder per study

[`HERMES_Experiments_Implementation_Plan.md`](experiments/HERMES_Experiments_Implementation_Plan.md) is the design behind the harness. The study index, tying each study to its code, results and paper, is [`../experiments/README.md`](../experiments/README.md).

- [`exp1/`](experiments/exp1/): the run guide, and the figures in [`figures/`](experiments/exp1/figures/).
- [`exp3/`](experiments/exp3/): the run guide and the future energy models.
- [`exp4/`](experiments/exp4/): the run guide, the design, methodology and results documents.
- [`exp5/`](experiments/exp5/): the reproducibility guide, readiness, findings and the plans for the remaining runs.
- [`planner_optimality/`](experiments/planner_optimality/): the problem statement, the results of each phase, and the [`proofs/`](experiments/planner_optimality/proofs/).

## `papers/`

- [`ferry/`](papers/ferry/): the FeRRy paper sources, built by [`assemble.py`](papers/ferry/assemble.py), with the reviewer-response drafts in [a subfolder](papers/ferry/noms_review/).
- [The HERMES paper folder](papers/hermes_sec26/): the HERMES paper's code audit, rebuttal draft and revision plan.

## Old paths to new paths

Folders and files that moved. File names did not change. Where an old folder has a more specific row, the more specific row applies.

| Old path | New path |
|---|---|
| `App/` | `hfl_nids/App/` |
| `Config/` | `hfl_nids/Config/` |
| `Analysis/` | `hfl_nids/Analysis/` |
| `ModelArchive/` | `hfl_nids/ModelArchive/` |
| `AppSetup/` | `setup/` |
| `FlightFramework/` | `third_party/flight/` |
| `Presentation Documents/` | `docs/presentations/` |
| `DeveloperDocs/architecture review/rl-decision-memo/` | `docs/hermes/architecture/rl_decision_memo/` |
| `DeveloperDocs/architecture review/` | `docs/overview/review_tooling/` |
| `DeveloperDocs/architecture documents/Hermes/` | `docs/hermes/architecture/` |
| `DeveloperDocs/architecture documents/HIFins/` | `docs/hfl_nids/architecture/` |
| `DeveloperDocs/architecture documents/` (the other files) | `docs/overview/` |
| `DeveloperDocs/Codebase Review/Hermes/` | `docs/hermes/code_review/` |
| `DeveloperDocs/Codebase Review/HIFINS/` | `docs/hfl_nids/code_review/` |
| `DeveloperDocs/Codebase Review/S-01_Link_Deserialization.md` | `docs/hermes/code_review/S-01_Link_Deserialization.md` |
| `DeveloperDocs/Codebase Review/` (the other files) | `docs/overview/` |
| `DeveloperDocs/Comparative Analysis/` | `docs/hermes/comparisons/` |
| `DeveloperDocs/Joint RL Methods/` | `docs/hermes/joint_rl_methods/` |
| `DeveloperDocs/figures/` | `docs/experiments/exp1/figures/` |
| `DeveloperDocs/planner_optimality/` | `docs/experiments/planner_optimality/` |
| `DeveloperDocs/paper/` | `docs/papers/ferry/` |
| `DeveloperDocs/` (everything else, by association) | `docs/` |

Files that sat directly in `DeveloperDocs/`, by where they went:

| Files that sat directly in `DeveloperDocs/` | New folder |
|---|---|
| `HERMES_FL_Scheduler_Design.md`, `HERMES_FL_Scheduler_Implementation_Plan.md`, `HERMES_Configuration_Reference.md`, `HERMES_Operations_Runbook.md`, `HERMES_Scheduler_Freeze.md`, `HERMES_PreRerun_Checklist.md` | `docs/hermes/` |
| `HERMES_Joint_RL_Methods.md` | `docs/hermes/joint_rl_methods/` |
| `FeRRy_Build_Plan.html`, `FeRRy_Learned_Pair_Score.html`, `FeRRy_DDIL_Robustness_Plan.md`, `FeRRy_DDIL_Unified_Plan.md` | `docs/hermes/ferry/` |
| `ACGAN_Additional_Training_Flaws_Analysis.md`, `ACGAN_Discriminator_Freezing_Analysis.md`, `ACGAN_Mode_Collapse_Fix_Implementation_Plan.md`, `GAN_Training_Mode_Collapse_Analysis.md`, `Validity_Training_NaN_Issue_Analysis_And_Solutions.md` | `docs/hfl_nids/gan_training/` |
| `ac-gan arch.md`, `ac-gan batch processing.md`, `ac-gan fix todo.md`, `ac-gan improvements 2.md`, `gan model architecture and freezing fix todo.txt`, `gan-production-statndards-need-to-add.txt`, `Saved Batch processing code snippet.md` | `docs/hfl_nids/gan_training/working_notes/` |
| `ac-gan output 2.txt`, `trainingOutput.txt` | `docs/hfl_nids/gan_training/training_logs/` |
| `HERMES_Experiments_Implementation_Plan.md` | `docs/experiments/` |
| `Experiment_1_Run_Guide.md` | `docs/experiments/exp1/` |
| `Experiment_3_Run_Guide.md`, `Exp3_Future_Energy_Models.md` | `docs/experiments/exp3/` |
| `Experiment_4_Run_Guide.md`, `HERMES_Experiment4_Integrated_Design_and_Plan.html`, `HERMES_Experiment4_Methodology_and_Implementation.md`, `HERMES_Experiment4_Jittery_Methodology.md`, `HERMES_Experiment4_L1_RF_Layer.md`, `HERMES_Experiment4_L2_Scheduling_Layer.md`, `HERMES_Matrix_Results.md`, `HERMES_SOTA_Comparison_Design.md`, `HERMES_SOTA_Results.md` | `docs/experiments/exp4/` |
| `Experiment_5_Energy_and_Budget_Findings.md`, `Experiment_5_Loss_Probes_Plan.md`, `Experiment_5_Per_Transfer_Band_Plan.md`, `Experiment_5_RL_Calibration_Findings.md`, `Experiment_5_Readiness.md`, `Experiment_5_Remaining_Runs.md`, `Experiment_5_Reproducibility_Guide.md`, `HERMES_SOTA_Baseline_Candidates.md` | `docs/experiments/exp5/` |
| `SEC26_Code_Audit.md`, `SEC26_Rebuttal_Draft.md`, `HERMES_Holistic_Paper_Revision_Plan.html` | `docs/papers/hermes_sec26/` |
| `HERMES_Related_Work_Notes.md` | `docs/papers/ferry/` |
| `exp4_analysis.py`, `exp4_figure.py`, `exp4_figure_layer1.py` | `scripts/exp4/` |
| `reslice.py`, `reslice2.py` | `scripts/exp3/` |
| `VR Education.md` | `docs/notes/` |

Notes:

- `results/`, `scripts/exp5/`, `experiments/`, `hermes/`, `tests/` and `pytest.ini` did not move.
- The Exp 3 analysis command writes its figures to `docs/experiments/exp1/figures/exp3*`, beside Exp 1's. No Exp 3 figure folder is committed.
- A `.html` file moved with its `.md` twin where both exist.

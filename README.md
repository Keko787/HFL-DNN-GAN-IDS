# HFL-DNN-GAN-NIDS / HERMES

A **Hierarchical Federated Learning + GAN-based Network Intrusion Detection System** for private and IoT networks, deployed over a mobile-mule-assisted four-tier architecture.

The repository holds two applications:

- **HFL-DNN-GAN-NIDS** in [`hfl_nids/`](hfl_nids/). The DNN intrusion-detection model, the GAN / AC-GAN / WGAN models (with the mode-collapse fixes from the September 2025 analysis), the CICIoT2023 and IoTBotNet data pipeline, and the Flower training and inference programs. See [`hfl_nids/README.md`](hfl_nids/README.md).
- **HERMES** in [`hermes/`](hermes/). The scheduling and transport substrate that drives mules, devices, edge servers and the cloud: a deterministic FL scheduler, a DDQN-based target selector, partial cross-mule FedAvg, RF / dock / cloud transports, and a TCP-backed orchestrator that brings the whole topology up on one laptop. FeRRy, its mission planner and pair learner, is inside it. See [`hermes/README.md`](hermes/README.md).

They connect at five points; see [How the apps connect](#how-the-apps-connect). Around them:

- [`experiments/`](experiments/) is the paper-experiment harness: Experiments 1, 3, 4 and 5 (federated vs centralized, the A1–A4 scheduler ablation, the integrated HERMES stack, and the FeRRy studies) and the planner optimality analysis. It writes resumable per-trial CSVs.
- [`scripts/`](scripts/) launches, scores and draws those runs. [`results/`](results/) holds what they recorded.
- [`tests/`](tests/), [`setup/`](setup/), [`docs/`](docs/) and [`third_party/flight/`](third_party/flight/) are described in [Repository layout](#repository-layout).

## Table of Contents

- [Team](#team)
- [Status](#status)
- [Architecture](#architecture)
  - [Tiers](#tiers)
  - [Programs (HERMES)](#programs-hermes)
  - [Two-pass mission flow](#two-pass-mission-flow)
- [How the apps connect](#how-the-apps-connect)
- [Models](#models)
- [Repository layout](#repository-layout)
- [Prerequisites](#prerequisites)
- [Installation & Setup](#installation--setup)
- [Datasets](#datasets)
- [Quick start (HERMES local emulation)](#quick-start-hermes-local-emulation)
- [Legacy training pipeline](#legacy-training-pipeline)
- [Experiments](#experiments)
  - [Experiment 5 — FeRRy](#experiment-5--ferry-ipdps-2027)
  - [Planner optimality analysis (supplementary)](#planner-optimality-analysis-supplementary)
- [Tests](#tests)
- [Operations & Configuration](#operations--configuration)
- [Developer documentation](#developer-documentation)
- [License](#license)
- [Old paths to new paths](#old-paths-to-new-paths)

---

## Team

**Faculty Advisors (2026)**
- Dr. Chenqi Qu
- Dr. Prasad Calyam

**Graduate Students (2026)**
- Kostage, Kevin 
- Wagle, Bishwas
- Bhamidipati, Subrahmanya Chandra
- Neupane, Kiran

**Undergraduate Students (2026)**
- Peppers, Sean

---

## Status

- **Phases 0–7 of the HERMES build are closed** (Sprint 2 chunks A–O + Phase 7 chunks P1–P5).
- Final test count: **410 passed, 22 deselected** (the deselects are the two known flaky tests — stochastic A/B at `rf=60 m` and the Flower-mode subprocess timeouts).
- **Experiment 1** (federated vs centralized at fixed radio) is complete (results under `results/`); **Experiment 3** (A1–A4 ablation) chunks are in flight.
- The next milestones are paper-experiment scaffolding and AERPAW deployment when the testbed returns.

See [`docs/hermes/HERMES_FL_Scheduler_Implementation_Plan.md`](docs/hermes/HERMES_FL_Scheduler_Implementation_Plan.md) for phase-by-phase status.

---

## Architecture

HERMES is **symmetric server/client at every tier-boundary** — every server has a matching client on the other side of the link. The mule's NUC is the only host that runs both a server role and a client role simultaneously: server-to-devices in-field (`HFLHostMission`) and client-to-server at dock (`ClientCluster`).

### Tiers

| Tier | Host | Programs resident | Scope |
|---|---|---|---|
| **Tier 1** — Edge Device | Device CPU | `ClientMission` (Flagger + Discriminator trainer + FL-client) | local data only |
| **Tier 2** — Edge Server | Stationary server | `HFLHostCluster` (registry, θ_gen, cross-mule FedAvg) + `ClusterCloudClient` | cluster |
| **Tier 2-mobile** — Mule NUC | Intel NUC on UAV/UGV | `L1 RL` channel actor + `FLScheduler` (with `TargetSelectorRL`) + `HFLHostMission` + `ClientCluster` | per-mission |
| **Tier 3** — Cloud | Chameleon / AERPAW | `Tier3Coordinator` (θ_gen refinement, cross-cluster rhythm) | global |

Within Layer 2 the scheduler is decoupled into **four stages**: S1 Eligibility → S2A Readiness (on-contact) → S2B FL Readiness Flag (on-device) → S3 Deadline & Priority, with an S3.5 intra-bucket selector and an S3a contact-clustering pass.

### Programs (HERMES)

Seven cooperating programs replace the original monolithic Flower server/client pair:

1. **`FLScheduler`** ([`hermes/scheduler/fl_scheduler.py`](hermes/scheduler/fl_scheduler.py)) — L2 scheduler on the mule's NUC. Owns *who* gets visited and per-device deadlines.
2. **`TargetSelectorRL`** ([`hermes/scheduler/selector/target_selector_rl.py`](hermes/scheduler/selector/target_selector_rl.py)) — DDQN intra-bucket next-target selector. Sub-model of S3.5; only ranks contact positions the deterministic stages already admitted.
3. **`HFLHostMission`** ([`hermes/mission/host_mission.py`](hermes/mission/host_mission.py)) — Mission-scope FL server on the mule's NUC. Runs the COLLECT (Pass 1) and DELIVER (Pass 2) sub-sessions and per-contact partial FedAvg.
4. **`ClientCluster`** ([`hermes/mule/client_cluster.py`](hermes/mule/client_cluster.py)) — Dock-handoff client on the mule's NUC. Owns the entire dock lifecycle (UP partial-aggregate / DOWN next-mission bundle); never trains.
5. **`ClientMission`** ([`hermes/mission/client_mission.py`](hermes/mission/client_mission.py)) — Edge-device FL client + flagger. Trains the discriminator **offline between mule visits**, computes a utility score (`w₁·perf + w₂·diversity_adjusted`), and beacons `FL_OPEN` when worth federating.
6. **`HFLHostCluster`** ([`hermes/cluster/host_cluster.py`](hermes/cluster/host_cluster.py)) — Cluster FL coordinator on Tier 2. Authoritative `DeviceRegistry`, slices missions per-mule, hosts θ_gen and the synth sample generator, runs cross-mule FedAvg, dispatches dock bundles.
7. **`L1 RL Module`** ([`hermes/l1/channel_utility.py`](hermes/l1/channel_utility.py)) — RF channel selection. As built it is the deterministic utility controller U(c, t), which picks the mule-to-base-station backhaul band once per mission (Exp 4 arm H3, `--l1-channel`). A channel-only DDQN ([`hermes/l1/channel_ddqn.py`](hermes/l1/channel_ddqn.py)) exists but has no trainer and is not wired into the process runtime. The original "trajectory" head moved up to `TargetSelectorRL` because mule navigation is mechanical between known device positions.

These are coordinated by four information flows: **intra-NUC** (L1 ↔ L2 ↔ HFL-Mission ↔ ClientCluster), **in-field RF link** (HFLHostMission ↔ ClientMission), **dock handoff** (ClientCluster ↔ HFLHostCluster), and **cloud sync** (HFLHostCluster ↔ Tier 3).

### Two-pass mission flow

Each mission is **two-pass**:

- **Pass 1 — COLLECT.** Mule walks scheduler-ranked contact positions; `HFLHostMission` pushes `θ_disc + synth` and pulls each device's pre-prepared `Δθ_disc`; per-contact partial FedAvg merges in-range deltas before folding into the running mission aggregate.
- **Inter-pass dock.** `ClientCluster` ships the mission aggregate to `HFLHostCluster`, which runs cross-mule FedAvg → `θ_disc'`, regenerates the synth batch, and emits cluster amendments. The DOWN bundle comes back to the mule.
- **Pass 2 — DELIVER.** Mule walks every contact greedily and pushes `θ_disc' + synth'` to all in-range devices; no Δθ is requested. Devices immediately start the next round of offline local training against `θ_disc'`.

Why two passes: every Δθ collected in Pass 1 was trained against the θ the cluster delivered in the previous mission's Pass 2, so cross-mule FedAvg is mathematically exact — async-FL drift becomes structurally impossible.

A textual diagram and the full happy-path / exception-path walkthrough live in [`docs/hermes/HERMES_FL_Scheduler_Design.md`](docs/hermes/HERMES_FL_Scheduler_Design.md) §§3–4.

---

## How the apps connect

The two applications are not joined by one bridge folder. They touch at five places. HERMES coordinates and carries the federated learning. The NIDS app supplies the model and the data being learned.

```mermaid
flowchart LR
    H["hermes: the scheduler, the transports, the mission, cluster and device programs"]
    X["experiments: exp3, exp4, exp5, planner_optimality"]
    E1["experiments exp1: its own TCP harness, runs neither app"]
    N["hfl_nids: the NIDS model, the GAN models, the loaders, the training programs"]
    H -->|"1 builds the model through exp4 model_task.py"| N
    X -->|"1 the exp4 driver reads the data once"| N
    H -.->|"2 the GAN side is a stub today"| N
    N -->|"3 --mode hermes starts a HERMES program"| H
    X -->|"5 runs HERMES, and the NIDS model in Exp 4 and 5"| H
```

1. **HERMES federates the NIDS model.** `hermes/processes/cluster.py` and `device.py` build the model through `experiments/exp4/model_task.py`, which imports `hfl_nids/Config`. The Exp 4 / Exp 5 driver (`experiments/exp4/driver.py`, `prep.py`) reads the data once through the same module and hands the processes `.npz` shards.
2. **The GAN side is planned, not wired.** `StubGeneratorHost` (`hermes/cluster/host_cluster.py`) stands in for the NIDS app's GAN models.
3. **`--mode hermes`.** `TrainingClient.py` and `HFLHost.py` start a HERMES `ClientMission` or `HFLHostCluster`. It is a wiring check; its local-training function is a stub.
4. **Shared environment.** Both apps use `setup/` and the `datasets` folder next to the repository.
5. **Experiments drive both.** `scripts/` launches and scores the runs.

The files on both sides of each point are in [`docs/overview/How_The_Apps_Connect.md`](docs/overview/How_The_Apps_Connect.md).

---

## Models

- **NIDS (canonical)** — DNN binary classifier defined by `create_CICIOT_Model` in [`hfl_nids/Config/modelStructures/NIDS/NIDS_Struct.py`](hfl_nids/Config/modelStructures/NIDS/NIDS_Struct.py). 5-layer Dense stack (`64 → 32 → 16 → 8 → 4 → 1`) with `BatchNormalization`, `Dropout(0.4)`, and L2-regularized kernels — ~4.7K params, ~18.8 KB at float32. This is what `--mode hermes` and Experiment 4 wire in. Conv1D → GRU → LSTM hybrids and IoT variants in the same module are alternatives, not the project default.
- **Discriminator** — multi-class real-vs-synthetic classifier ([`hfl_nids/Config/modelStructures/GAN/discriminatorStruct.py`](hfl_nids/Config/modelStructures/GAN/discriminatorStruct.py)).
- **Generator** — GAN-based traffic synthesizer ([`hfl_nids/Config/modelStructures/GAN/generatorStruct.py`](hfl_nids/Config/modelStructures/GAN/generatorStruct.py)).
- **GAN / AC-GAN / WGAN** — combined adversarial models ([`hfl_nids/Config/modelStructures/GAN/ganStruct.py`](hfl_nids/Config/modelStructures/GAN/ganStruct.py)). The AC-GAN central trainer carries the September-2025 mode-collapse fixes (3:1 D-to-G ratio, label-smoothing rebalance, generator-LR slowdown, discriminator health monitoring). See [`docs/hfl_nids/gan_training/ACGAN_Mode_Collapse_Fix_Implementation_Plan.md`](docs/hfl_nids/gan_training/ACGAN_Mode_Collapse_Fix_Implementation_Plan.md) and [`docs/hfl_nids/gan_training/GAN_Training_Mode_Collapse_Analysis.md`](docs/hfl_nids/gan_training/GAN_Training_Mode_Collapse_Analysis.md).

Trained checkpoints are kept under [`hfl_nids/ModelArchive/`](hfl_nids/ModelArchive/) (NIDS, GAN, AC-GAN, WGAN versions).

---

## Repository layout

```
README.md               this file
hfl_nids/               HFL-DNN-GAN-NIDS application
  README.md             what it is, how to run it, how it connects to HERMES
  App/                  TrainingApp (HFLHost, Client) and InferenceApp (Detection, Generation)
  Config/               modelStructures (NIDS, GAN), ModelTrainingConfig, SessionConfig, DatasetConfig
  Analysis/             dataset, model-performance and system-performance analysis
  ModelArchive/         saved model checkpoints
hermes/                 HERMES: scheduler, mission, mule, cluster, l1, transport, types, processes, observability
  README.md             code map of the package, and how it connects to the NIDS app
experiments/            code that runs and that training imports (commit-checked)
  README.md             study index: code, tooling, results, docs, paper, which app each exercises
scripts/                tooling around the runs: launch, score, tables, figures (not commit-checked)
  exp3/ exp4/ exp5/     per-study scripts; exp5 holds the campaign launcher
results/                what the runs recorded (never edited)
tests/                  unit/, integration/, golden/; README says which tests cover which app
setup/                  requirements files, testbed node setup, Docker files
third_party/flight/     vendored Flight (successor of FLoX); nothing imports it, kept for comparison
docs/                   the documents, filed by association
  overview/             the whole repository, including How_The_Apps_Connect.md
  hfl_nids/  hermes/  experiments/  papers/  presentations/  notes/
LICENSE  pytest.ini  .gitignore  .gitattributes
```

Each top folder has a README that says what it is. [`docs/README.md`](docs/README.md) indexes the documents.

---

## Prerequisites

- Ubuntu 22.04 LTS with CUDA 12 drivers (P100 / M40 supported) for GPU runs; CPU works for the multi-process orchestrator.
- **Python 3.10** (the dev venv lives at `.venv310/`).
- For Windows development the runbook lists Git Bash, PowerShell, and `cmd.exe` activation paths.

---

## Installation & Setup

```bash
# Clone
git clone https://github.com/Keko787/HFL-DNN-GAN-IDS.git
cd HFL-DNN-GAN-IDS

# Create the venv (one-time)
python3.10 -m venv .venv310

# Activate
source .venv310/bin/activate                # Linux / macOS
# source .venv310/Scripts/activate          # Git Bash on Windows
# .venv310\Scripts\Activate.ps1             # PowerShell

# Core HERMES + test deps (always required):
pip install -r setup/requirements_core.txt
pip install pytest

```

`requirements_core.txt` also pins the NIDS app's stack (TensorFlow 2.15, Keras 2.15, Flower 1.9), so it is the install for the legacy Flower path, AC-GAN and the dataset loaders too. `requirements_edge.txt` is the frozen environment of one AERPAW edge node; it has machine-specific lines and is not for a workstation install.

**Testbed-node bootstrap (optional):**
```bash
python3 setup/AERPAW_node_Setup.py        # AERPAW node
python3 setup/Chameleon_node_Setup.py     # Chameleon node
```

**Containerized deploy:** Dockerfiles for client + server and a `docker-compose.yml` are under [`setup/DockerSetup/`](setup/DockerSetup/).

---

## Datasets

1. Download **CIC IoT2023** from the [CIC website](https://www.unb.ca/cic/datasets/iotdataset-2023.html).
2. Put the CSV files in a `datasets` folder **next to the repository folder** (the same parent), under `datasets/CICIOT2023/`:

```bash
mkdir -p ../datasets
unzip CICIoT2023.zip -d ../datasets/CICIOT2023      # run from the repository root
```

Loader: [`hfl_nids/Config/SessionConfig/datasetLoadProcess.py`](hfl_nids/Config/SessionConfig/datasetLoadProcess.py). IoTBotnet is also supported as an alternate dataset for the legacy client.

---

## Quick start (HERMES local emulation)

The multi-process orchestrator brings the whole topology up on a single laptop via real subprocesses + TCP. End-to-end runtime: under 30 s for the smallest viable topology (1 cluster + 1 mule + 1 device).

**1. Verify the artefact:**
```bash
pytest tests/integration/test_e2e_topology.py -v
```

**2. Smallest viable smoke topology** (save as `scripts/run_smoke.py`):
```python
from hermes.processes import (
    ClusterConfig, DeviceConfig, MuleConfig,
    MultiProcessOrchestrator, TopologyConfig,
)

def main() -> None:
    topo = TopologyConfig(
        cluster=ClusterConfig(
            cluster_id="c-smoke",
            dock_host="127.0.0.1", dock_port=0,        # 0 = ephemeral
            synth_batch_size=2, min_participation=1,
        ),
        mules=[MuleConfig(
            mule_id="m-smoke",
            rf_host="127.0.0.1", rf_port=0,
            rf_range_m=60.0, session_ttl_s=3.0,
            n_missions=1,
        )],
        devices=[DeviceConfig(
            device_id="d-smoke", position=(0.0, 0.0, 0.0),
        )],
    )
    orch = MultiProcessOrchestrator(topo, capture_output=True)
    try:
        orch.start_all(timeout=20.0)
        orch.mule_handles["m-smoke"].proc.wait(timeout=30.0)
    finally:
        orch.shutdown_all(timeout=5.0, cleanup_tmpdir=False)
        print(f"\nrun dir = {orch.tmpdir}")

if __name__ == "__main__":
    main()
```

```bash
python scripts/run_smoke.py
```

JSONL events (`cluster-c-smoke.jsonl`, `mule-m-smoke.jsonl`, `device-d-smoke.jsonl`) land in the printed run dir. Expected event sequence: `cluster_ready` → `mule_ready` → `device_ready` → `mule_bootstrapped` → `dock_bootstrapped` → `mission_started` → `device_served`×N (Pass 1) → `up_bundle_ingested` → `cluster_round_closed` → `device_served`×N (Pass 2) → `mission_completed` → `metrics_snapshot` → `service_stopped`.

**Sprint-2 DoD topology** (1 cluster + 2 mules + 5 devices, 3 stationary + 2 mobile):
```python
mules = [
    MuleConfig(mule_id="m1", expected_devices=["d1", "d2", "d3"],
               rf_host="127.0.0.1", rf_port=0, rf_range_m=60.0),
    MuleConfig(mule_id="m2", expected_devices=["d4", "d5"],
               rf_host="127.0.0.1", rf_port=0, rf_range_m=60.0),
]
devices = [DeviceConfig(device_id=f"d{i+1}", position=(i*10.0, 0.0, 0.0))
           for i in range(5)]
```

`rf_range_m` controls how aggressively S3a clusters in-range devices into a single contact event: `30` → mostly N=1 contacts, `60` (validated default) → 2–3 devices per contact, `120` → most of a slice falls into one or two large contacts.

The full cold-start guide, diagnostics, and dock/cloud topology recipes are in [`docs/hermes/HERMES_Operations_Runbook.md`](docs/hermes/HERMES_Operations_Runbook.md).

---

## Legacy training pipeline

The original Flower-based binaries are preserved for backwards compatibility and to provide a zero-risk rollback path. They default to `--mode legacy`; pass `--mode hermes` to dispatch into the new code.

The programs use paths relative to their own folder, so run each from its folder, with the repository root and `hfl_nids/` on `PYTHONPATH`. Write `<repo>` as the full path of the repository folder. [`hfl_nids/README.md`](hfl_nids/README.md) has the PyCharm setup and more.

### Federated Training (Host)
```bash
cd hfl_nids/App/TrainingApp/HFLHost
PYTHONPATH="<repo>:<repo>/hfl_nids" python3 HFLHost.py --help
PYTHONPATH="<repo>:<repo>/hfl_nids" python3 HFLHost.py <usual-args>                  # legacy Flower server
PYTHONPATH="<repo>:<repo>/hfl_nids" python3 HFLHost.py <usual-args> --mode hermes    # HERMES path (wiring check)
```

### Localized & Federated Training (Client)
```bash
cd hfl_nids/App/TrainingApp/Client
PYTHONPATH="<repo>:<repo>/hfl_nids" python3 TrainingClient.py --help
PYTHONPATH="<repo>:<repo>/hfl_nids" python3 TrainingClient.py <usual-args>                  # legacy Flower client
PYTHONPATH="<repo>:<repo>/hfl_nids" python3 TrainingClient.py <usual-args> --mode hermes    # HERMES path (wiring check)
# Default uses CICIOT2023 dataset; use --dataset IOTBOTNET for IoTBotnet.
```

On Windows (PowerShell), set the variable first, with `;` between the paths: `$env:PYTHONPATH = "<repo>;<repo>/hfl_nids"`, then `py -3.11 TrainingClient.py ...`.

### Demo (centralized AC-GAN)
```bash
cd hfl_nids/App/TrainingApp/Client
PYTHONPATH="<repo>:<repo>/hfl_nids" python3 TrainingClient.py --model_type AC-GAN --model_training Both \
                          --trainingArea Central --dataset CICIOT --save_name Test1
```

The mode-switch contract (M1–M7) is enforced by [`tests/unit/test_mode_switch.py`](tests/unit/test_mode_switch.py): argparse defaults, subprocess smoke under both modes, a repo-wide grep that hermes imports stay inside the `if args.mode == "hermes":` branch, and shared-venv compatibility.

---

## Experiments

The paper-experiment harness is under [`experiments/`](experiments/). It owns the seed schedule, writes per-trial CSV rows, and is checkpoint-and-resume safe (the CSV log's already-done set is consulted on every trial) so multi-session AERPAW reservations don't lose work.

| # | What it measures | Status |
|---|---|---|
| **1** | Federated vs Centralized at fixed radio (10 Mbps shaped link) | **complete** (results in [`results/exp1_chameleon*.csv`](results/)) |
| **2** | Traditional vs adaptive radio (RL channel selection) | deferred — telemetry-side, not FL |
| **3** | Centralized FL vs mule heuristics vs HERMES scheduling (A1–A4 ablation) | in-flight |
| **4** | Integrated HERMES vs traditional FL — all metrics | run (results in [`results/exp4_*`](results/)); some budgeted cells owe a re-run before they are cited ([pre-re-run checklist](docs/hermes/HERMES_PreRerun_Checklist.md)) |
| **5** | FeRRy: Studies 5.1–5.15 on the real-process stack (IPDPS 2027) | built; pilots running ([reproducibility guide](docs/experiments/exp5/Experiment_5_Reproducibility_Guide.md)) |

Per-experiment drivers, sim envs, arm definitions (`arm_a1.py`, `arm_mule.py`, `train_a4.py`), metrics, and analysis notebooks live under `experiments/exp1/`, `experiments/exp3/`, and `experiments/analysis/`. See [`docs/experiments/HERMES_Experiments_Implementation_Plan.md`](docs/experiments/HERMES_Experiments_Implementation_Plan.md) for the full design and Definition of Done per chunk; [`docs/experiments/exp3/Exp3_Future_Energy_Models.md`](docs/experiments/exp3/Exp3_Future_Energy_Models.md) covers the Option B / Option C propulsion-energy extensions kept in the back pocket.

**Standalone run guides** (full prerequisites, topology, knobs, resume, troubleshooting):
- [`docs/experiments/exp1/Experiment_1_Run_Guide.md`](docs/experiments/exp1/Experiment_1_Run_Guide.md)
- [`docs/experiments/exp3/Experiment_3_Run_Guide.md`](docs/experiments/exp3/Experiment_3_Run_Guide.md)
- [`docs/experiments/exp4/Experiment_4_Run_Guide.md`](docs/experiments/exp4/Experiment_4_Run_Guide.md) (Exp 4, and in §2.6–2.8 every Exp 5 flag)
- [`docs/experiments/exp5/Experiment_5_Reproducibility_Guide.md`](docs/experiments/exp5/Experiment_5_Reproducibility_Guide.md) (Exp 5: setup, stages, levers, scoring, reproduction)

The subsections below are quick-reference distillations of those guides.

### Experiment 1 — Federated vs Centralized at fixed radio

**Topology.** 1 server + 4 clients, each client owning one disjoint partition of CIC-IoT-2023. The server is the single clock authority and the only writer of the trial CSV. The grid sweeps `D_pd ∈ {payload sizes}`, `R ∈ {round counts}`, and `arm ∈ {Centralized, FL}`.

**Single-host quick run** (4 client subprocesses + 1 server, all on `127.0.0.1`):
```bash
# Smoke (2 trials per cell, one filter cell):
N_TRIALS=2 FILTER=Dpd=10MB,R=5 bash experiments/exp1/setup/launch_local.sh

# Full grid → results/exp1.csv:
bash experiments/exp1/setup/launch_local.sh

# Custom output path (e.g., the jittery cell):
OUT=results/exp1_jittery.csv bash experiments/exp1/setup/launch_local.sh
```

`launch_local.sh` reads `OUT`, `N_TRIALS`, `BASE_SEED`, `SERVER_PORT`, `N_CLIENTS`, and `FILTER` from the environment and tees server / client logs into `logs/exp1_*.log`.

**Manual server + clients** (when you want to run clients on different hosts):
```bash
python -m experiments.exp1.server \
    --client d1@127.0.0.1:partition=0 \
    --client d2@127.0.0.1:partition=1 \
    --client d3@127.0.0.1:partition=2 \
    --client d4@127.0.0.1:partition=3 \
    --bind-port 9000 \
    --output results/exp1.csv \
    --n-trials 20 --base-seed 42

# In a separate shell per client:
python -m experiments.exp1.client \
    --client-id d1 --server 127.0.0.1:9000 --data-partition 0
```

A pre-built Chameleon topology is shipped at [`experiments/exp1/setup/configs/exp1_chameleon.json`](experiments/exp1/setup/configs/exp1_chameleon.json).

**Network shaping (Chameleon side).** Use `shape_link.sh` on each client node to apply or remove the 10 Mbps cap (and the optional jittery overlay):
```bash
sudo bash experiments/exp1/setup/shape_link.sh apply               # 10 Mbps TBF cap
sudo bash experiments/exp1/setup/shape_link.sh apply --jittery     # +30% delay jitter + 2% loss
sudo bash experiments/exp1/setup/shape_link.sh status              # show current qdiscs
sudo bash experiments/exp1/setup/shape_link.sh remove --jittery    # drop netem only (TBF stays)
sudo bash experiments/exp1/setup/shape_link.sh remove              # drop ALL shaping
```

**Resume.** Re-running the same `--output` CSV skips already-completed `(cell_id, arm, trial_index)` rows; a crashed mid-grid run picks up exactly where it stopped.

**Analysis.** Six driver scripts under [`experiments/analysis/`](experiments/analysis/) consume the trial CSVs directly. Run the top-level panel first, then the cleaner / single-purpose figures:
```bash
# Full panel + summary + paired-tests CSV → docs/experiments/exp1/figures/exp1/
python -m experiments.analysis.exp1 \
    --csv results/exp1_chameleon.csv \
    --figures-dir docs/experiments/exp1/figures/exp1

# Cleaner energy figure (FL pooled across Dpd, Centralized broken out by Dpd):
python -m experiments.analysis.exp1_energy_clean \
    --csv results/exp1_chameleon_no1gb.csv \
    --out docs/experiments/exp1/figures/exp1/exp1_energy_clean.png

# R* regression + residuals + per-cell-means table:
python -m experiments.analysis.exp1_rstar_clean \
    --csv results/exp1_chameleon_no1gb.csv \
    --out-dir docs/experiments/exp1/figures/exp1

# Primary-vs-jittery deep dive (3 figures: walltime, energy, per-trial scatter):
python -m experiments.analysis.exp1_jittery_deep_dive \
    --csv-primary results/exp1_chameleon_no1gb.csv \
    --csv-jittery results/exp1_chameleon_jittery.csv \
    --out-dir docs/experiments/exp1/figures/exp1_jittery

# Calibration sensitivity (combined 2×5 grid, primary vs jittery):
python -m experiments.analysis.exp1_sensitivity_combined \
    --csv-primary results/exp1_chameleon_no1gb.csv \
    --csv-jittery results/exp1_chameleon_jittery.csv \
    --out docs/experiments/exp1/figures/exp1/sensitivity_combined.png
```
Each script also exposes loaders (`load_trials`, `summarize`, `per_row_energy`) for notebook use; `--help` lists the full knob set. See [`docs/experiments/exp1/Experiment_1_Run_Guide.md` §8](docs/experiments/exp1/Experiment_1_Run_Guide.md) for the end-to-end procedure.

### Experiment 3 — A1–A4 scheduler ablation

The A1 (Centralized FL), A2 (round-robin mule), A3 (deadline-feasibility mule), and A4 (HERMES `TargetSelectorRL`) arms run against [`experiments.exp3.sim_env.Exp3Sim`](experiments/exp3/sim_env.py) — no real subprocesses needed. The grid sweeps `N`, `β` (deadline tightness), `rrf` (RF range), `deadline_het`, and `jittery`.

**Step 1 — train the A4 selector** (paper-grade runs require trained weights; otherwise A4 falls back to a random-init DDQN and the runner refuses with `--require-trained-a4`):
```bash
python -m experiments.exp3.train_a4 \
    --episodes 400 \
    --rf-range-m 60 \
    --output weights/a4_selector.npz
```

**Step 2 — run the trial grid:**
```bash
# Full grid (A1–A4 × N×β×rrf×deadline_het×jittery × n_trials), paper-grade:
python -m experiments.exp3.runner_main \
    --csv results/exp3.csv \
    --selector-weights weights/a4_selector.npz \
    --require-trained-a4 \
    --n-trials 20

# Smoke (subset of arms / axes):
python -m experiments.exp3.runner_main \
    --csv results/exp3_smoke.csv \
    --arms A1 A4 \
    --N 5 --beta 1.0 --rrf 60 --deadline-het 0 --jittery 0 \
    --n-trials 2 \
    --selector-weights weights/a4_selector.npz
```

Useful knobs (full list via `python -m experiments.exp3.runner_main --help`):

- `--N 5 10 20`, `--beta 0.25 0.5 1.0 2.0`, `--rrf 30 60 120`, `--deadline-het 0 1`, `--jittery 0 1` — independent-variable sweeps.
- `--clean-upload-bytes / --clean-upload-bps / --jittery-upload-bytes / --jittery-upload-bps` — per-cell network model (default jittery cell is 10 MB / 1 Mbps + 2 % loss + 30 % latency jitter, matching Exp 1's `--jittery`).
- `--jittery-a1-dead-zone-pct` — fraction of A1 clients marked persistently long-range-unreachable in jittery cells (defaults: clean = 0 %, jittery = 60 %). Models correlated terrain blockage / range-edge SNR collapse that an i.i.d. per-round failure rate can't capture.
- `--timeout-s 300` — soft per-trial wall-clock budget (warning only; the runner records `status=timeout` and continues).
- `--base-seed 42` — paired-seed reproducibility across arms.

**Resume.** `--csv` is checkpoint-and-resume; re-running with the same path picks up only the cells not yet written.

**Analysis.** Run the cross-arm sanity audit first (it confirms A2 / A3 / A4 actually make different decisions before you trust the panel), then render the six paper figures:
```bash
# Step A — sanity check: do A2/A3/A4 disagree on which contact to visit?
python -m experiments.exp3.audit_arm_agreement \
    --selector-weights weights/a4_selector.npz \
    --seeds 20 --n-devices 10 --beta 0.25 --rrf 60.0

# Step B — full panel (all regimes pooled, paired clean+jittery boxes per arm):
python -m experiments.analysis.exp3 \
    --csv results/exp3.csv \
    --figures-dir docs/experiments/exp1/figures/exp3 \
    --jittery-filter all

# Step C — regime-specific panels for the appendix:
python -m experiments.analysis.exp3 --csv results/exp3.csv \
    --figures-dir docs/experiments/exp1/figures/exp3_clean   --jittery-filter clean
python -m experiments.analysis.exp3 --csv results/exp3.csv \
    --figures-dir docs/experiments/exp1/figures/exp3_jittery --jittery-filter jittery
```
The panel writes six figures (A2-vs-A1, A3-vs-A2, A4-vs-A3, β-sweep, rrf-sweep, ρ_contact bar chart) plus `exp3_paired_tests.csv` for paper-table reproducibility. Sensitivity TOMLs under [`experiments/calibration_sensitivity/`](experiments/calibration_sensitivity/) swap the energy / idle priors for the calibration sweep. See [`docs/experiments/exp3/Experiment_3_Run_Guide.md` §9](docs/experiments/exp3/Experiment_3_Run_Guide.md) for the end-to-end procedure.

### Experiment 5 — FeRRy (IPDPS 2027)

**Full procedure: [`docs/experiments/exp5/Experiment_5_Reproducibility_Guide.md`](docs/experiments/exp5/Experiment_5_Reproducibility_Guide.md)** covers setup, every stage, the levers, scoring, outputs and provenance, determinism, troubleshooting, and the open decisions. **What is ready to run, and what is not and why:** [`docs/experiments/exp5/Experiment_5_Readiness.md`](docs/experiments/exp5/Experiment_5_Readiness.md).

**What it is.** Exp 5 evaluates FeRRy, the HERMES build of contributions C1–C5, in fifteen studies (5.1–5.15). It runs on the real-process stack: one cluster, K mules and N device processes over loopback TCP, with real Keras training on CICIoT2023, on a simulated mission clock.

It reuses Exp 4's harness: every trial is one run of `python -m experiments.exp4.runner_main` with the FeRRy flags. [`scripts/exp5/launch.py`](scripts/exp5/launch.py) turns each stage of the campaign into those runs, using the settings in [`scripts/exp5/params.toml`](scripts/exp5/params.toml).

The studies and their arms are in [`FeRRy_Build_Plan.html`](docs/hermes/ferry/FeRRy_Build_Plan.html) (Experiments). Every flag is in the [Exp 4 Run Guide](docs/experiments/exp4/Experiment_4_Run_Guide.md) §2.6–2.8 and the [Configuration Reference](docs/hermes/HERMES_Configuration_Reference.md) §17–20.

**Does a stack trial train the RL score?** No. A trial only *flies* a learned score from a checkpoint (`--pair-checkpoint`, `--policy-checkpoint`). Training is the separate FerrySim campaign (the `rl` stages). It runs after the knee pilot and before batch 2, because Study 5.5's verdict decides F's in-flight slot.

**The command.** Run everything from the repository root:
- `scripts/exp5/exp5.sh` on Linux or macOS;
- `scripts\exp5\exp5` on Windows.

Below, `exp5` stands for either. They run the launcher with the interpreter in `EXP5_PYTHON`. Use a conda environment with Python 3.11.9 and `setup/requirements_exp4.txt`, not a Windows venv. Put the 169 CICIoT2023 CSVs in `../datasets/CICIOT2023/`.

```bash
exp5 check
```
Checks the machine (interpreter, package pins, dataset, code, memory, disk) and lists what each stage still needs.

**Reproduce the headline (reviewers, a few hours).** This reruns Study 5.3's headline cell with batch 1's own arguments and seeds, compares every trial with the recorded one, then runs 5.3's analysis on it:
```bash
exp5 run quick --yes
```
```bash
exp5 report quick
```
```bash
exp5 score quick
```

**Run the campaign.** Each group runs its stages in order. It stops where a person must read a report or set a value in `params.toml`, and resumes where it stopped:
```bash
exp5 run pilots --yes
```
```bash
exp5 report knee --apply
```
```bash
exp5 run rl --yes
```
```bash
exp5 run batches --yes
```
```bash
exp5 score batches
```
Between the pilots and the RL stages, FerrySim's cells are re-pinned to the measured knee (a one-time code change). The knee pilot also sets τ, the accuracy threshold for time to τ, by a rule fixed in advance; 0.82 is kept as a second τ.

Git leaves the event traces out. `exp5 pack <stage>` archives a stage's traces with a checksum for a release, and `exp5 unpack <stage>` restores them for re-scoring.

**Levers.** These change a setting for one run without editing `params.toml`:
- `--trials`, `--seed`, `--missions`, `--contact-regime`, `--tau`, `--dataset`;
- `--jobs`, `--mem-gb`, `--devices`;
- `--set KEY=VALUE` for any other setting;
- `--study` and `--arms` to narrow what runs;
- `--smoke` for a one-trial dry run.

Every run's manifest records the commit, environment, dataset fingerprint, settings, overrides and every job's command. `exp5 --help` lists every command, stage and option.

### Planner optimality analysis (supplementary)

A supporting study of Ferry's route planner, separate from the paper's experiments: how hard the planning problem is, and how far the planner's plans fall from the best plan. It runs the planner unchanged (`hermes/scheduler/plan/`) on seeded layouts and compares its plans with an exact solver (6 to 20 devices) and with an upper bound (24 to 96 devices). It needs only numpy, scipy, matplotlib and pytest; none of the Experiment 1–5 setup.

| What | Where |
|---|---|
| Problem statement and results write-ups | [`docs/experiments/planner_optimality/`](docs/experiments/planner_optimality/) |
| Proofs (T1: how hard the problem is; T3: the planner's stop placement and route search; T4: when the long-reach setting wins) | [`docs/experiments/planner_optimality/proofs/proofs.tex`](docs/experiments/planner_optimality/proofs/proofs.tex) |
| Code | [`experiments/planner_optimality/`](experiments/planner_optimality/) |
| Tests | `tests/unit/test_planner_optimality_*.py` |
| Frozen results and their provenance | [`results/planner_optimality/`](results/planner_optimality/) ([`PROVENANCE.md`](results/planner_optimality/PROVENANCE.md)) |

```bash
python -m pytest tests/unit/test_planner_optimality_*.py               # 145 tests
python -m experiments.planner_optimality.runs match --out OUT/phase3    # planner vs exact solver, 528 small layouts
python -m experiments.planner_optimality.phase4 placement --out OUT/phase4   # also stopcount, route, tour
python -m experiments.planner_optimality.phase5 all --workers 10 --out OUT/phase5   # the gap study, about 2.5 hours on 10 workers
python -m experiments.planner_optimality.phase5_report --out OUT/phase5             # tables and charts from saved runs
```

Pass `--out` with a new folder so the frozen results stay as they are.

---

## Tests

```bash
# Verify the install (~370+ unit tests, < 15 s):
python -m pytest tests/unit -q

# Full fast suite (skipping the two pre-existing flaky tests):
pytest tests/ -q --deselect tests/integration/test_contact_selector_ab.py \
                 --deselect tests/unit/test_mode_switch.py

# Slow integration suite (real subprocesses, ~30 s):
pytest tests/ -m slow

# A single test:
pytest tests/integration/test_e2e_faults.py::test_pass_2_unreachable_device_marked_undelivered -v
```

Integration coverage spans the e2e topology, two-pass contact, fault injection, TCP RF / dock / cloud links, scheduler re-rank, contact selector A/B, observability JSONL, and the mule supervisor (single + two-pass).

---

## Operations & Configuration

- **Cold-start, mode switching, diagnostics, AERPAW deployment** → [`docs/hermes/HERMES_Operations_Runbook.md`](docs/hermes/HERMES_Operations_Runbook.md).
- **Every tunable** (utility weights, FL_Threshold, min-participation, selector reward weights, DDQN hyperparameters, feature scaling, deadline floors, beacon window, bucket priority order) with `file:line`, default, surface (config field / constructor arg / module constant), and rationale → [`docs/hermes/HERMES_Configuration_Reference.md`](docs/hermes/HERMES_Configuration_Reference.md).
- **Observability**: each process emits JSONL events under the orchestrator's run dir; counters/gauges/timers go through `MetricsRegistry` and surface in `metrics_snapshot` events at shutdown.

---

## Developer documentation

Authoritative design / planning docs (under [`docs/`](docs/)):

- [`HERMES_FL_Scheduler_Design.md`](docs/hermes/HERMES_FL_Scheduler_Design.md) — tier/program responsibilities, two-pass mission flow, state machines, message schemas.
- [`HERMES_FL_Scheduler_Implementation_Plan.md`](docs/hermes/HERMES_FL_Scheduler_Implementation_Plan.md) — phase-by-phase build plan with DoD per chunk.
- [`HERMES_Configuration_Reference.md`](docs/hermes/HERMES_Configuration_Reference.md) — single source of truth for every tunable.
- [`HERMES_Operations_Runbook.md`](docs/hermes/HERMES_Operations_Runbook.md) — first-boot guide, diagnostics, deployment.
- [`HERMES_Experiments_Implementation_Plan.md`](docs/experiments/HERMES_Experiments_Implementation_Plan.md) — paper-experiment scaffolding (Exp 1, Exp 3, shared trial harness).
- [`Experiment_1_Run_Guide.md`](docs/experiments/exp1/Experiment_1_Run_Guide.md) — standalone run guide for Experiment 1.
- [`Experiment_3_Run_Guide.md`](docs/experiments/exp3/Experiment_3_Run_Guide.md) — standalone run guide for Experiment 3.
- [`Experiment_4_Run_Guide.md`](docs/experiments/exp4/Experiment_4_Run_Guide.md) — Experiment 4, and every Exp 5 runner flag (§2.6–2.8).
- [`Experiment_5_Reproducibility_Guide.md`](docs/experiments/exp5/Experiment_5_Reproducibility_Guide.md) — Experiment 5: setup, stages, levers, scoring and reproduction.
- [`Exp3_Future_Energy_Models.md`](docs/experiments/exp3/Exp3_Future_Energy_Models.md) — Option B (retry/revisit) and Option C (adaptive in-cluster positioning) propulsion-energy extensions.
- AC-GAN analyses & fix plans:
  - [`GAN_Training_Mode_Collapse_Analysis.md`](docs/hfl_nids/gan_training/GAN_Training_Mode_Collapse_Analysis.md)
  - [`ACGAN_Mode_Collapse_Fix_Implementation_Plan.md`](docs/hfl_nids/gan_training/ACGAN_Mode_Collapse_Fix_Implementation_Plan.md)
  - [`ACGAN_Discriminator_Freezing_Analysis.md`](docs/hfl_nids/gan_training/ACGAN_Discriminator_Freezing_Analysis.md)
  - [`ACGAN_Additional_Training_Flaws_Analysis.md`](docs/hfl_nids/gan_training/ACGAN_Additional_Training_Flaws_Analysis.md)
  - [`Validity_Training_NaN_Issue_Analysis_And_Solutions.md`](docs/hfl_nids/gan_training/Validity_Training_NaN_Issue_Analysis_And_Solutions.md)
  - [`ac-gan arch.md`](docs/hfl_nids/gan_training/working_notes/ac-gan%20arch.md) and [`ac-gan batch processing.md`](docs/hfl_nids/gan_training/working_notes/ac-gan%20batch%20processing.md)

---

## License

This project is licensed under the [MIT License](LICENSE).

---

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

# How the two applications connect

This repository holds two applications.

- **HFL-DNN-GAN-NIDS** (`hfl_nids/`). The intrusion-detection model, the GAN / AC-GAN / WGAN models, the CICIoT2023 and IoTBotNet data pipeline, and the Flower training and inference programs. Its README: [`hfl_nids/README.md`](../../hfl_nids/README.md).
- **HERMES** (`hermes/`). The mule-assisted hierarchical federated-learning system: the scheduler, the transports, and the mission, cluster and device programs. FeRRy, its mission planner and pair learner, is inside it. Its README: [`hermes/README.md`](../../hermes/README.md).

They are not joined by one bridge folder. They touch at five places. HERMES coordinates and carries the federated learning. The NIDS app supplies the model and the data being learned. This page names the files on both sides of each touchpoint.

```mermaid
flowchart LR
    subgraph H["hermes"]
        HP["processes: cluster.py, device.py"]
        HS["cluster: StubGeneratorHost"]
        HB["bundles carry the weights"]
    end
    subgraph X["experiments"]
        MT["exp4: model_task.py"]
        DR["exp4: driver.py and prep.py"]
        E1["exp1: its own TCP harness, runs neither app"]
        EX["exp3, exp4, exp5, planner_optimality"]
    end
    subgraph N["hfl_nids"]
        NM["Config: NIDS model and dataset loaders"]
        NG["Config: GAN models"]
        NT["App: TrainingClient.py and HFLHost.py"]
    end
    SC["scripts: launch and score"]
    SU["setup and the datasets folder"]
    HP -->|"1 builds and trains the model"| MT
    DR -->|"1 reads the CSVs once"| MT
    DR -->|"1 writes npz shards the processes read"| HP
    MT -->|"1 imports"| NM
    HS -.->|"2 stands in for"| NG
    NT -->|"3 mode hermes"| H
    SU --- N
    SU --- H
    EX -->|"5 run"| H
    SC -->|"5 launch and score"| EX
    SC --> E1
```

Solid arrows are code that runs today. The dotted arrow is a planned link that is not built.

## 1. HERMES federates the NIDS model

HERMES's cluster and device processes train and aggregate the DNN-IDS model on CICIoT2023 data. They build the model through `experiments/exp4/model_task.py`, which imports it from the NIDS app. The data takes a different route: the Exp 4 / Exp 5 driver reads the CSVs once per trial, through the same module, and hands the processes `.npz` files.

| HERMES side | Link | NIDS side |
|---|---|---|
| `hermes/processes/cluster.py` (reads the seed weights with `load_weights` and the held-out set with `load_xy` and `load_family`, plain numpy; scores with `evaluate_theta`, which builds the model) | `experiments/exp4/model_task.py` | `hfl_nids/Config/modelStructures/NIDS/NIDS_Struct.py` (`create_CICIOT_Model`, through `build_ids_model`) |
| `hermes/processes/device.py` (reads its shard with `load_xy`, plain numpy; trains with `make_local_train_fn`, which builds the model) | the same module | the same `NIDS_Struct.py` |
| `experiments/exp4/driver.py` (`_build_task`, once per trial) and `experiments/exp4/prep.py` (`prepare_trial`, which writes `shard-NNN.npz`, `test.npz` and `theta_init.npz`) | `load_ciciot_task_canonical` in `experiments/exp4/model_task.py` | `hfl_nids/Config/DatasetConfig/CICIOT2023_Sampling/ciciot2023DatasetLoadV2.py` and `hfl_nids/Config/DatasetConfig/Dataset_Preprocessing/datasetPreprocess.py` |

- `model_task.py` calls `_ensure_nids_importable()` before its lazy `from Config...` imports. That puts `hfl_nids/` on `sys.path`, so a spawned device or cluster process finds `Config` with no `PYTHONPATH`. `tests/unit/test_model_task_nids_path.py` covers it.
- The weights travel in HERMES's bundles (`hermes/types/bundles.py`). Devices train locally. The mule averages per contact (`hermes/mission/partial_fedavg.py`). The cluster averages across mules (`hermes/cluster/cross_mule_fedavg.py`).
- The imports are lazy and only run on the real-model path. Without a train shard or an initial weights file, the processes use a stub trainer and a 13-parameter stub model instead.
- This route is a workaround that already existed. `hermes/` reaches up into `experiments/` to get the NIDS app. A cleaner route is a follow-up and is not part of the reorganization.

## 2. The GAN side of the design

In the design, the bundles carry the generator and discriminator weights (θ_gen, θ_disc) and a synthetic batch from the NIDS app's GAN models.

**In the code, nothing in `hermes/` or `experiments/` imports those GAN models yet.** `StubGeneratorHost` (`hermes/cluster/host_cluster.py`) stands in for them. `hermes/processes/cluster.py` builds one. It carries the discriminator weights and returns zero-filled arrays as the synthetic batch. The real generator is meant to plug in through the `GeneratorHost` protocol in the same file.

| HERMES side | NIDS side (not connected yet) |
|---|---|
| `hermes/cluster/host_cluster.py` (`GeneratorHost`, `StubGeneratorHost`) | `hfl_nids/Config/modelStructures/GAN/generatorStruct.py`, `discriminatorStruct.py`, `ganStruct.py` |

What is real: the DNN-IDS model moving through HERMES (point 1). What is planned: the GAN models doing the same. The August architecture review tracks this gap as step 4, "Bridge the stacks" (R-17 and R-18 in [`01_Refactoring_Strategy.md`](01_Refactoring_Strategy.md)).

## 3. The NIDS programs' `--mode hermes` switch

The two NIDS training programs default to `--mode legacy`, the Flower path. With `--mode hermes` they start a HERMES program and print a ready line.

| NIDS side | HERMES side |
|---|---|
| `hfl_nids/App/TrainingApp/Client/TrainingClient.py` (`_run_hermes_main`) | `hermes.mission.ClientMission`, `hermes.transport.LoopbackRFLink`, `hermes.types.DeviceID` |
| `hfl_nids/App/TrainingApp/HFLHost/HFLHost.py` (`_run_hermes_main`) | `hermes.cluster.HFLHostCluster`, `DeviceRegistry`, `hermes.cluster.host_cluster.StubGeneratorHost`, `hermes.transport.LoopbackDockLink` |

- The imports sit inside `_run_hermes_main`, so the legacy path never loads `hermes`. `tests/unit/test_mode_switch.py` checks this.
- Each program appends the repository root to `sys.path` (`os.path.abspath('../../../..')`) so `hermes` is found from its run folder. See [`hfl_nids/README.md`](../../hfl_nids/README.md) for how to run them.
- **This is a wiring check, not training.** The `TrainingClient.py` function that stands in for local training raises `RuntimeError` if it is called. `HFLHost.py` builds a cluster with a `StubGeneratorHost` and an empty registry, then exits. Neither trains or serves anything.

## 4. Shared environment

| Shared thing | Where | Used by |
|---|---|---|
| Requirements files | `setup/requirements_core.txt`, `requirements_edge.txt`, `requirements_exp4.txt` | HERMES, the tests and the NIDS app's TensorFlow and Flower stack (core); an AERPAW edge node's frozen environment (edge); Exp 4 and Exp 5 (exp4) |
| Testbed node setup, Docker files | `setup/AERPAW_node_Setup.py`, `setup/Chameleon_node_Setup.py`, `setup/DockerSetup/` | HERMES's testbed runs; the Docker files are for the legacy NIDS Flower client and server |
| CICIoT2023 data | a `datasets/CICIOT2023` folder next to the repository folder | the NIDS loaders (a `../` path from their run folder) and `experiments/exp4/model_task.py` (or the folder named in `HERMES_CICIOT_DIR`) |
| Import path | `pytest.ini` has `pythonpath = hfl_nids` | the tests, so `import Config` and `import App` work |

## 5. Experiments drive both

| Study | What it runs | NIDS model in use |
|---|---|---|
| Exp 1 (`experiments/exp1/`) | neither app: a self-contained TCP harness that times federated and centralized transfers; clients send filler bytes | no |
| Exp 3 (`experiments/exp3/`) | HERMES's scheduler policies (`hermes/scheduler/`) in the A1 to A4 ablation, on a simulator | no |
| Exp 4 (`experiments/exp4/`) | the integrated HERMES stack | yes, through point 1 |
| Exp 5 (`experiments/exp4/` harness, FeRRy arms) | FeRRy, which lives inside `hermes/` | yes, through point 1 |
| Planner optimality (`experiments/planner_optimality/`) | FeRRy's route planner, compared with exact solvers | no |

`scripts/` launches and scores these runs. `scripts/exp5/launch.py` turns each Exp 5 stage into runs of `python -m experiments.exp4.runner_main`. `results/` holds what they recorded. The index with the docs, results and paper for each study is [`experiments/README.md`](../../experiments/README.md).

The paths in older documents and in recorded results name the layout before the reorganization. The old-to-new table is in [`docs/README.md`](../README.md).

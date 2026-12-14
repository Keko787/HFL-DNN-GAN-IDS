# `hfl_nids/` — HFL-DNN-GAN-NIDS

HFL-DNN-GAN-NIDS is a network intrusion detection system built on hierarchical federated learning. It holds:

- a DNN binary classifier for intrusion detection (CICIoT2023 and IoTBotNet data);
- GAN, AC-GAN and WGAN models that synthesize traffic;
- the Flower-based training programs (a federated host and a client) and the inference programs;
- the data loaders and preprocessing for the datasets above.

The other application in this repository is HERMES, in [`../hermes/`](../hermes/). The two are connected at five points. See [How this connects to HERMES](#how-this-connects-to-hermes) and [`../docs/overview/How_The_Apps_Connect.md`](../docs/overview/How_The_Apps_Connect.md).

## Folders

| Folder | What is in it |
|---|---|
| [`hfl_nids/App/TrainingApp/`](../hfl_nids/App/TrainingApp/) | `Client/TrainingClient.py` (local, central and federated training) and `HFLHost/HFLHost.py` (the Flower federated host). Both take `--mode legacy` (default) or `--mode hermes`. |
| [`hfl_nids/App/InferenceApp/`](../hfl_nids/App/InferenceApp/) | `Detection/` (intrusion detection, live and adversarial) and `Generation/` (AC-GAN evaluation and distribution checks). |
| [`hfl_nids/Config/modelStructures/`](../hfl_nids/Config/modelStructures/) | Model definitions: `NIDS/NIDS_Struct.py` (the DNN-IDS and its variants) and `GAN/` (generator, discriminator, GAN). |
| [`hfl_nids/Config/ModelTrainingConfig/`](../hfl_nids/Config/ModelTrainingConfig/) | Training loops, split into client configs (central and federated) and host configs (fit-on-end, model management). |
| [`hfl_nids/Config/SessionConfig/`](../hfl_nids/Config/SessionConfig/) | Argument parsing, dataset loading, model creation and hyperparameters. |
| [`hfl_nids/Config/DatasetConfig/`](../hfl_nids/Config/DatasetConfig/) | Loaders and sampling for CICIoT2023, IoTBotNet 2020, RT-IoT 2022 and live data, and the preprocessing step. |
| [`hfl_nids/Analysis/`](../hfl_nids/Analysis/) | Dataset, model-performance and system-performance analysis scripts. |
| [`hfl_nids/ModelArchive/`](../hfl_nids/ModelArchive/) | Saved model checkpoints. The Config files read and write their checkpoints here; the training programs' own save paths are relative to the working directory, so they resolve outside the repository, as they did before the move. |

The names `App`, `Config`, `Analysis` and `ModelArchive` are kept as they were. The code imports `App` and `Config` by those names, so `hfl_nids/` itself must be on the import path (see below).

## Models

- **NIDS (canonical)**: the DNN binary classifier `create_CICIOT_Model` in [`hfl_nids/Config/modelStructures/NIDS/NIDS_Struct.py`](../hfl_nids/Config/modelStructures/NIDS/NIDS_Struct.py). A dense stack of 64, 32, 16, 8, 4 and 1 units, with batch normalization, dropout 0.4 and L2-regularized kernels. About 4.7K parameters.
- **GAN family**: [`generatorStruct.py`](../hfl_nids/Config/modelStructures/GAN/generatorStruct.py), [`discriminatorStruct.py`](../hfl_nids/Config/modelStructures/GAN/discriminatorStruct.py) and [`ganStruct.py`](../hfl_nids/Config/modelStructures/GAN/ganStruct.py). The AC-GAN central trainer carries the September 2025 mode-collapse fixes. The analyses are in [`../docs/hfl_nids/gan_training/`](../docs/hfl_nids/gan_training/).

## Data

The programs read CICIoT2023 from a `datasets` folder that sits **next to the repository folder**, not inside it:

```
<parent>/
  <repo>/            this repository
  datasets/
    CICIOT2023/      the CICIoT2023 CSV files
```

The paths in the code are relative to the run folder, five `../` up from it (for example `../../../../../datasets/CICIOT2023_POISONEDLF33`). Run the programs from their own folder, as below, and they find it. Get the data from the [CIC IoT 2023 page](https://www.unb.ca/cic/datasets/iotdataset-2023.html). The loader is [`hfl_nids/Config/SessionConfig/datasetLoadProcess.py`](../hfl_nids/Config/SessionConfig/datasetLoadProcess.py).

## Running it from the terminal

Install the requirements from the repository root first: `pip install -r setup/requirements_core.txt`.

The programs use paths relative to their own folder, so run them from there. Put the repository root and `hfl_nids/` on `PYTHONPATH`. Write `<repo>` as the full path of the repository folder.

Windows (PowerShell):

```powershell
cd hfl_nids/App/TrainingApp/Client
$env:PYTHONPATH = "<repo>;<repo>/hfl_nids"
py -3.11 TrainingClient.py --help
```

Linux or macOS:

```bash
cd hfl_nids/App/TrainingApp/Client
PYTHONPATH="<repo>:<repo>/hfl_nids" python3 TrainingClient.py --help
```

The federated host runs the same way from `hfl_nids/App/TrainingApp/HFLHost`:

```bash
cd hfl_nids/App/TrainingApp/HFLHost
PYTHONPATH="<repo>:<repo>/hfl_nids" python3 HFLHost.py --help
```

Central training example (a centralized AC-GAN run):

```bash
cd hfl_nids/App/TrainingApp/Client
PYTHONPATH="<repo>:<repo>/hfl_nids" python3 TrainingClient.py --model_type AC-GAN --model_training Both \
    --trainingArea Central --dataset CICIOT --save_name Test1
```

`--help` lists every argument. Pass `--dataset IOTBOTNET` for IoTBotNet.

Both programs default to `--mode legacy`, the Flower path. `--mode hermes` is a wiring check; see the next section.

If the program stops on a TensorFlow import error before it prints anything, that is the Python environment, not these instructions. Check the install against `setup/requirements_core.txt`.

## Running it from PyCharm

1. Open the repository folder as the project.
2. Right-click `hfl_nids` and choose **Mark Directory as > Sources Root**. Then `import App` and `import Config` resolve.
3. In the run configuration of `TrainingClient.py` or `HFLHost.py`, set the **working directory** to the file's own folder (for example `hfl_nids/App/TrainingApp/Client`). The relative dataset and `ModelArchive` paths depend on it.
4. For `--mode hermes`, `hermes` must be importable. With the working directory set as in step 3, the programs add the repository root to `sys.path` themselves. As a safeguard, set `PYTHONPATH` in the run configuration to `<repo>;<repo>/hfl_nids`.

## How this connects to HERMES

HERMES ([`../hermes/`](../hermes/)) federates the model and data this app supplies. The full account, with the files on both sides, is [`../docs/overview/How_The_Apps_Connect.md`](../docs/overview/How_The_Apps_Connect.md). In short:

1. **HERMES federates the NIDS model.** HERMES's cluster and device processes (`hermes/processes/cluster.py`, `device.py`) build the DNN-IDS through `experiments/exp4/model_task.py`, which imports `hfl_nids/Config/modelStructures/NIDS` from here. The Exp 4 / Exp 5 driver (`experiments/exp4/driver.py`, `prep.py`) reads CICIoT2023 once per trial through `hfl_nids/Config/DatasetConfig` and hands the processes `.npz` shards.
2. **The GAN side is planned, not wired.** Nothing in `hermes/` or `experiments/` imports the GAN models in this folder. `StubGeneratorHost` (`hermes/cluster/host_cluster.py`) stands in for them.
3. **`--mode hermes`.** `TrainingClient.py` and `HFLHost.py` import `hermes` only in that mode, and start a HERMES `ClientMission` or `HFLHostCluster`. This is a wiring check. `TrainingClient.py`'s local-training function raises if it is called, so nothing trains in this mode.
4. **Shared environment.** Both apps use `setup/` and the `datasets` folder next to the repository.
5. **Experiments drive both.** Exp 4 and Exp 5 fly HERMES with this app's model. See [`../experiments/README.md`](../experiments/README.md).

The tests that cover this side are `tests/unit/test_mode_switch.py` and `tests/unit/test_model_task_nids_path.py`. `pytest.ini` sets `pythonpath = hfl_nids`, so the tests need no `PYTHONPATH`.

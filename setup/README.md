# `setup/` — environment and deployment files

| File | What it is for |
|---|---|
| [`requirements_core.txt`](requirements_core.txt) | The pinned packages for HERMES and the tests. With `pytest` this is enough to run the multi-process HERMES path. Python 3.10. |
| [`requirements_edge.txt`](requirements_edge.txt) | The pinned packages for the NIDS app: the Flower training path, the AC-GAN code and the dataset loaders. |
| [`requirements_exp4.txt`](requirements_exp4.txt) | Experiment 4's pinned stack (Python 3.11.9). It reproduces the committed Exp 4 results exactly. Experiment 5 uses it too. |
| [`AERPAW_node_Setup.py`](AERPAW_node_Setup.py) | Installer for an AERPAW testbed node (apt and pip packages only). |
| [`Chameleon_node_Setup.py`](Chameleon_node_Setup.py) | Installer for a Chameleon testbed node. |
| [`DockerSetup/`](DockerSetup/) | `Dockerfile.client`, `Dockerfile.server` and `docker-compose.yml`. These build the legacy NIDS Flower client and server. They are not used by HERMES. |

Both applications use this folder. See [`../docs/overview/How_The_Apps_Connect.md`](../docs/overview/How_The_Apps_Connect.md), point 4.

Install, from the repository root:

```bash
pip install -r setup/requirements_core.txt
pip install pytest
pip install -r setup/requirements_edge.txt     # only for the NIDS app
```

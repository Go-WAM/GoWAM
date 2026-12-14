<div align="center">

<img src="assets/gowam-title.svg" alt="GoWAM" width="360">

### World Action Models with Subgoal Imagination

[![Project Page](https://img.shields.io/badge/🌐%20Project-Page-blue.svg)](https://go-wam.github.io/)
[![Paper](https://img.shields.io/badge/📄%20Paper-arXiv-b31b1b.svg)](#)
[![Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20Checkpoint-LIBERO--Plus-ffcc00.svg)](https://huggingface.co/WhitemainJoey/GoWAM/tree/main/libero_plus)
[![Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20Checkpoint-RoboDojo-ffcc00.svg)](https://huggingface.co/WhitemainJoey/GoWAM/tree/main/robodojo)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
<img src="assets/teaser.png" alt="GoWAM subgoal imagination, simulation benchmarks, and real-world manipulation" width="100%">

</div>

**GoWAM** is a goal-aware world action model for long-horizon robot manipulation.
It combines short-horizon future-frame prediction with subtask completion-state
supervision, subtask-structured historical memory, and joint video–action
self-distillation. At inference, the policy predicts action chunks from the
current observation, robot state, and task instruction.

This repository provides GoWAM model code, training recipes, and evaluation
tools for **LIBERO-Plus** and **RoboDojo**. Both checkpoints and their normalization
statistics are hosted in [WhitemainJoey/GoWAM](https://huggingface.co/WhitemainJoey/GoWAM).

<a id="news"></a>
## 📰 News

- **[Coming Soon]** Our paper will be available on arXiv.

<a id="contents"></a>
## 📚 Contents

- [✨ Highlights](#highlights)
- [🗂️ Repository Layout](#repository-layout)
- [⚙️ Environment](#environment)
- [📦 Model Assets & Checkpoints](#model-assets-and-checkpoints)
- [🧩 Data Preparation](#data-preparation)
- [🚀 Training](#training)
- [🧪 LIBERO-Plus Evaluation](#libero-plus-evaluation)
- [🧪 RoboDojo Evaluation](#robodojo-evaluation)
- [📊 Results](#results)
- [🙏 Acknowledgements](#acknowledgements)
- [📄 License](#license)

<a id="highlights"></a>
## ✨ Highlights

- **Subgoal-guided visual supervision.** Jointly predicting short-horizon future
  frames and subtask completion states connects local dynamics with task goals.
- **Subtask-structured historical memory.** Visual context from completed
  subtasks supplies task-progress information during training.
- **Joint video–action self-distillation.** Memory-conditioned predictions guide
  a shared-weight student through both video and action objectives.
- **Memory-free action inference.** The student predicts actions directly,
  without historical memory, subgoal generation, or future video rollout.

<div align="center">
  <img src="assets/model_arch.png" alt="GoWAM training with shared-weight memory-conditioned and memory-free pathways, and action-only inference" width="100%">
</div>

Training uses subgoal imagination and historical context to teach task progress;
deployment uses the memory-free student pathway. The figures above are from the
GoWAM paper. The teaser's LIBERO-Plus baseline is our Fast-WAM reproduction.

<a id="repository-layout"></a>
## 🗂️ Repository Layout

```text
GoWAM/
├── assets/                    # Paper teaser and model overview
├── src/fastwam/               # LIBERO-Plus inference model
├── training/                  # LIBERO-Plus training model and recipe
├── robodojo/                  # RoboDojo model, training, and policy adapter
├── experiments/libero/        # LIBERO-Plus simulator interface and workers
├── scripts/                   # Model downloads, evaluation, and result checks
├── docs/                      # Data, model, training, and evaluation guides
├── manifests/                 # Model checksums and benchmark settings
├── model_assets/              # Normalization statistics
└── reference_results/         # Task outcomes and benchmark summaries
```

<a id="environment"></a>
## ⚙️ Environment

Use separate environments for the two benchmarks. Run the installation commands
from the repository root.

### LIBERO-Plus — Python 3.11

```bash
conda create -n gowam-libero python=3.11 -y
conda activate gowam-libero
pip install -U pip setuptools wheel
pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
pip install -e '.[sim]'
```

Install [LIBERO-Plus](https://github.com/sylvestf/LIBERO-plus) at commit
`4976dc30028e805ff8094b55501d532c48fec182`, including its simulation assets.
System dependencies include EGL/OpenGL and ImageMagick/Wand. See the
[environment and protocol guide](docs/REPRODUCE.md).

### RoboDojo policy — Python 3.10

```bash
conda create -n gowam-robodojo python=3.10 -y
conda activate gowam-robodojo
pip install -U pip setuptools wheel
pip install -e './robodojo[policy]' --extra-index-url https://download.pytorch.org/whl/cu128
```

Prepare the Isaac Sim 5.1 client environment and benchmark assets using the
[RoboDojo installation guide](https://robodojo-benchmark.com/doc/usage/install-and-download/).
The benchmark checkout and adapter setup are described in
[RoboDojo evaluation](docs/ROBODOJO.md).

<a id="model-assets-and-checkpoints"></a>
## 📦 Model Assets & Checkpoints

GoWAM uses the Wan VAE, text encoder, and tokenizer together with a
benchmark-specific GoWAM checkpoint and normalization statistics. Training also
uses the Wan video DiT and an ActionDiT initialization.

### Wan Base Components

Obtain the VAE and text encoder from
[Wan2.2-TI2V-5B](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B) and the tokenizer
from [Wan2.1-T2V-1.3B](https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B).
Arrange the inference assets as follows:

```text
wan_models/
└── Wan-AI/
    ├── Wan2.2-TI2V-5B/
    │   ├── Wan2.2_VAE.pth
    │   └── models_t5_umt5-xxl-enc-bf16.pth
    └── Wan2.1-T2V-1.3B/google/umt5-xxl/
        ├── tokenizer_config.json
        ├── spiece.model
        ├── special_tokens_map.json
        └── tokenizer.json
```

Pass this directory as `--wan-root` when evaluating. See
[Model files](docs/MODELS.md) for checksums and loading details.

### GoWAM Checkpoints

| Benchmark | Hugging Face checkpoint | Local directory |
| --- | --- | --- |
| LIBERO-Plus | [GoWAM/libero_plus](https://huggingface.co/WhitemainJoey/GoWAM/tree/main/libero_plus) | `checkpoints/libero_plus_best/` |
| RoboDojo | [GoWAM/robodojo](https://huggingface.co/WhitemainJoey/GoWAM/tree/main/robodojo) | `checkpoints/robodojo/` |

Each directory contains `model.pt` and its matching `dataset_stats.json`.
Download them from the repository root:

```bash
python scripts/download_models.py --benchmark libero-plus --output checkpoints/libero_plus_best
python scripts/download_models.py --benchmark robodojo --output checkpoints/robodojo
```

The downloader checks file sizes and SHA256 checksums using
[`manifests/model_downloads.json`](manifests/model_downloads.json).

### ActionDiT Initialization

For training, generate the ActionDiT backbone from the Wan video DiT. Follow the
initialization commands in the [LIBERO-Plus training guide](training/README.md)
or [RoboDojo training guide](robodojo/README.md), then precompute text embeddings
for the selected dataset.

<a id="data-preparation"></a>
## 🧩 Data Preparation

Training uses LeRobot trajectories, subtask annotations, normalization
statistics, and cached text embeddings.

| Benchmark | Dataset | Format | Preparation |
| --- | --- | --- | --- |
| LIBERO-Plus | [physical-intelligence/libero](https://huggingface.co/datasets/physical-intelligence/libero) | LeRobot v2.0, 10 FPS | [Download, fields, and annotations](docs/LIBERO_DATA.md) |
| RoboDojo | [RoboDojo EE16](https://huggingface.co/datasets/RoboDojo-Benchmark/RoboDojo/tree/main/data/RoboDojo_ee_lerobot_v30_video) | LeRobot v3.0, 25 FPS | [Download and training view](docs/ROBODOJO_DATA.md) |

The guides include pinned dataset revisions, annotation examples, and the
environment variables used by the training recipes.

<a id="training"></a>
## 🚀 Training

Both recipes use a global batch size of 128, 10 epochs, learning rate `1e-4`,
and distillation weight `0.5`.

### LIBERO-Plus

After preparing the dataset, model initialization, and text embeddings, launch
from the `training` directory:

```bash
cd training
PYTHONPATH=src python -m accelerate.commands.launch \
  --config_file scripts/accelerate_configs/accelerate_zero1_ds.yaml \
  --num_processes 8 --main_process_port 29710 scripts/train.py
```

This recipe uses eight GPUs, four samples per GPU, and four accumulation steps.
See [LIBERO-Plus training](training/README.md) for preparation and checkpoint evaluation.

### RoboDojo

On each of four 8-GPU nodes, set `NODE_RANK` to 0–3 and `MASTER_ADDR` to the
first node's address. Launch from the `robodojo` directory:

```bash
cd robodojo
PYTHONPATH=src python -m accelerate.commands.launch \
  --config_file scripts/accelerate_configs/accelerate_zero1_ds.yaml \
  --num_machines 4 --num_processes 32 --machine_rank "$NODE_RANK" \
  --deepspeed_multinode_launcher standard --same_network \
  --main_process_ip "$MASTER_ADDR" --main_process_port 29710 scripts/train.py
```

This recipe uses 32 GPUs, four samples per GPU, and one accumulation step.
See [RoboDojo training](robodojo/README.md) for data preparation, initialization,
and text-cache commands.

<a id="libero-plus-evaluation"></a>
## 🧪 LIBERO-Plus Evaluation

Activate `gowam-libero`. Run evaluation commands from the repository root,
replacing `/path/to/...` with local paths.

```bash
# Evaluate one task on one GPU.
python scripts/evaluate.py --mode smoke \
  --checkpoint checkpoints/libero_plus_best/model.pt --wan-root /path/to/wan_models \
  --libero-root /path/to/LIBERO-plus --output /path/to/libero_smoke

# Evaluate all 10,030 tasks on eight GPUs.
python scripts/evaluate.py --mode full \
  --checkpoint checkpoints/libero_plus_best/model.pt --wan-root /path/to/wan_models \
  --libero-root /path/to/LIBERO-plus --output /path/to/libero_full
```

The full run writes `comparison.json`. Add `--resume` to reuse completed task
results. The [evaluation guide](docs/REPRODUCE.md) lists CPU file checks,
benchmark settings, and result aggregation commands.

<a id="robodojo-evaluation"></a>
## 🧪 RoboDojo Evaluation

Activate `gowam-robodojo`. Install the policy adapter into your
[RoboDojo checkout](docs/ROBODOJO.md), then run evaluation from the GoWAM root:

```bash
python robodojo/install_policy.py --robodojo-root /path/to/RoboDojo

# Evaluate one episode.
python scripts/evaluate_robodojo.py --mode smoke \
  --robodojo-root /path/to/RoboDojo --model-dir checkpoints/robodojo \
  --wan-root /path/to/wan_models --policy-env gowam-robodojo --eval-env RoboDojo

# Evaluate the full benchmark on eight GPUs.
python scripts/evaluate_robodojo.py --mode full --gpu-ids 0,1,2,3,4,5,6,7 \
  --robodojo-root /path/to/RoboDojo --model-dir checkpoints/robodojo \
  --wan-root /path/to/wan_models --policy-env gowam-robodojo --eval-env RoboDojo
```

The full run evaluates 54 task configurations covering 42 tasks and 2,100
episodes with seed 0. Results are written under `RoboDojo/eval_result/` and
`RoboDojo/smoke_results/`. See [RoboDojo evaluation](docs/ROBODOJO.md) for
configuration and metric aggregation.

<a id="results"></a>
## 📊 Results

### LIBERO-Plus Success Rate

Success rates (%) over 10,030 tasks, with one trial per task.
Total is weighted by the number of tasks in each suite.

| Method | Spatial | Object | Goal | Long | Total |
| --- | ---: | ---: | ---: | ---: | ---: |
| **GoWAM** | **87.18** | **85.70** | **72.83** | **69.75** | **78.72** |

Performance across the seven perturbation dimensions:

| Method | Camera | Robot | Language | Light | Background | Noise | Layout |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **GoWAM** | 56.22 | 76.77 | 93.23 | 95.18 | 68.40 | 81.01 | 82.23 |

The run completed all 10,030 tasks, with **7,896 successes**.
See the [summary](reference_results/libero_plus_best/summary.json) and
[task outcomes](reference_results/libero_plus_best/tasks.csv).

### RoboDojo Score and Success Rate

Each cell reports **Score / Success Rate (%)** for seed 0. Score measures
partial task completion on a 0–100 scale; success rate measures full task
completion. Generalization combines each task's 25 standard and 25 randomized
episodes. Metrics are averaged over tasks within each capability, then equally
over the five capabilities.

| Method | Generalization | Precision | Long-Horizon | Memory | Open | Average |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **GoWAM** | 9.43 / 6.00 | 15.46 / 11.00 | 22.36 / 13.75 | 5.37 / 5.00 | 0.60 / 0.50 | **10.64 / 7.25** |

The run covers **42 tasks, 54 configurations, and 2,100 episodes**.
See the [summary](reference_results/robodojo/summary.json) and
[per-configuration outcomes](reference_results/robodojo/tasks.csv).

<a id="acknowledgements"></a>
## 🙏 Acknowledgements

GoWAM builds on [FastWAM](https://github.com/yuantianyuan01/FastWAM),
[LIBERO-Plus](https://github.com/sylvestf/LIBERO-plus),
[RoboDojo](https://github.com/RoboDojo-Benchmark/RoboDojo), and
[XPolicyLab](https://github.com/XPolicyLab/XPolicyLab). We thank their authors and
contributors for the model code, datasets, simulators, and evaluation tools.
The documentation layout follows [AHA-WAM](https://github.com/serene-sivy/AHA-WAM).

<a id="license"></a>
## 📄 License

This repository uses the [MIT License](LICENSE). Third-party code retains its
original licenses; see [Third-party notices](THIRD_PARTY_NOTICES.md).

# GoWAM

## English

GoWAM learns world-action policies with subgoal supervision, visual memory, and self-distillation. This repository contains model code, training recipes, and evaluation tools for LIBERO-Plus and RoboDojo.

### Highlights

- **Subgoal supervision:** intermediate visual targets and subtask instructions guide training.
- **Visual memory:** a separate cross-attention branch provides history context during training.
- **Self-distillation:** the model transfers memory-conditioned predictions to a task-only policy.

### Contents

[Model assets](#model-assets-and-checkpoints) · [Environment](#environment) · [Data and training](#data-and-training) · [Evaluation](#evaluation) · [Results](#results)

### Model assets and checkpoints

| Benchmark | Model repository | Local directory |
|---|---|---|
| LIBERO-Plus | [GoWAM/libero_plus](https://huggingface.co/WhitemainJoey/GoWAM/tree/main/libero_plus) | `checkpoints/libero_plus_best/` |
| RoboDojo | [GoWAM/robodojo](https://huggingface.co/WhitemainJoey/GoWAM/tree/main/robodojo) | `checkpoints/robodojo/` |

Both models are hosted in [WhitemainJoey/GoWAM](https://huggingface.co/WhitemainJoey/GoWAM), under `libero_plus/` and `robodojo/`. Each model uses `model.pt` and its matching `dataset_stats.json`. Download from the repository root:

```bash
python scripts/download_models.py --benchmark libero-plus --output checkpoints/libero_plus_best
python scripts/download_models.py --benchmark robodojo --output checkpoints/robodojo
```

The download tool checks file sizes and SHA256 checksums. Prepare the Wan VAE, text encoder, and tokenizer as shown in [Model files](docs/MODELS.md).

### Environment

Use separate environments for the two benchmarks.

**LIBERO-Plus — Python 3.11**

```bash
conda create -n gowam-libero python=3.11 -y
conda activate gowam-libero
pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
pip install -e '.[sim]'
```

Install [LIBERO-Plus](https://github.com/sylvestf/LIBERO-plus) at commit `4976dc30028e805ff8094b55501d532c48fec182`, including its simulation assets. System dependencies include EGL/OpenGL and ImageMagick/Wand. See [LIBERO-Plus evaluation](docs/REPRODUCE.md).

**RoboDojo policy — Python 3.10**

```bash
conda create -n gowam-robodojo python=3.10 -y
conda activate gowam-robodojo
pip install -e './robodojo[policy]' --extra-index-url https://download.pytorch.org/whl/cu128
```

Install the Isaac Sim 5.1 client environment and benchmark assets using the [RoboDojo installation guide](https://robodojo-benchmark.com/doc/usage/install-and-download/). Checkout revision and adapter setup are listed in [RoboDojo evaluation](docs/ROBODOJO.md).

### Data and training

Training uses LeRobot datasets, subtask annotations, and cached text embeddings. The benchmark-specific guides describe the data layout, initialization assets, and launch commands:

- [LIBERO training data](docs/LIBERO_DATA.md) and [training](training/README.md)
- [RoboDojo training data](docs/ROBODOJO_DATA.md) and [training](robodojo/README.md)

### Evaluation

Run these commands from the repository root. Replace `/path/to/...` with local paths.

**LIBERO-Plus**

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

The full run writes `comparison.json`. Add `--resume` to continue from completed task results. CPU file checks and protocol settings are described in [the evaluation guide](docs/REPRODUCE.md).

**RoboDojo**

Install the policy adapter into your RoboDojo checkout:

```bash
python robodojo/install_policy.py --robodojo-root /path/to/RoboDojo
```

Then evaluate one episode:

```bash
python scripts/evaluate_robodojo.py --mode smoke \
  --robodojo-root /path/to/RoboDojo --model-dir checkpoints/robodojo \
  --wan-root /path/to/wan_models --policy-env gowam-robodojo --eval-env RoboDojo
```

For the full benchmark, use `--mode full --gpu-ids 0,1,2,3,4,5,6,7`. The runner evaluates 54 task configurations with their native episode counts and writes results under the RoboDojo checkout. See [RoboDojo evaluation](docs/ROBODOJO.md) for setup and result aggregation.

### Results

| Benchmark | Success rate (%) | Evaluation |
|---|---:|---|
| LIBERO-Plus | **78.72** | 10,030 tasks, one trial per task |
| RoboDojo | **7.25** | Mean across five capability dimensions, seed 0 |

LIBERO-Plus: Spatial **87.18**, Object **85.70**, Goal **72.83**, Long **69.75**. RoboDojo: 42 tasks, 54 configurations, 2,100 episodes. Numeric reference results are in `reference_results/`.

### Repository layout

| Directory | Contents |
|---|---|
| `src/fastwam/` | LIBERO-Plus inference model |
| `training/` | LIBERO-Plus training model and recipe |
| `robodojo/` | RoboDojo model, training recipe, and policy adapter |
| `experiments/libero/` | LIBERO-Plus simulator interface and workers |
| `scripts/` | Model downloads and evaluation commands |
| `manifests/` | Model checksums and benchmark settings |
| `model_assets/` | Normalization statistics |
| `reference_results/` | Task outcomes and benchmark summaries |

### Acknowledgements

Built on [FastWAM](https://github.com/yuantianyuan01/FastWAM), [LIBERO-Plus](https://github.com/sylvestf/LIBERO-plus), [RoboDojo](https://github.com/RoboDojo-Benchmark/RoboDojo), and [XPolicyLab](https://github.com/XPolicyLab/XPolicyLab). See [LICENSE](LICENSE) and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

---

## 中文

GoWAM 通过子目标监督、视觉记忆和自蒸馏学习世界动作策略。本仓库提供 LIBERO-Plus 和 RoboDojo 的模型代码、训练配方及评测工具。

### 方法特点

- **子目标监督：**通过中间视觉目标和子任务指令指导训练。
- **视觉记忆：**独立的交叉注意力分支在训练时提供历史上下文。
- **自蒸馏：**将带记忆分支的预测传递给仅使用任务指令的策略。

### 模型文件与权重

| Benchmark | 模型仓库 | 本地目录 |
|---|---|---|
| LIBERO-Plus | [GoWAM/libero_plus](https://huggingface.co/WhitemainJoey/GoWAM/tree/main/libero_plus) | `checkpoints/libero_plus_best/` |
| RoboDojo | [GoWAM/robodojo](https://huggingface.co/WhitemainJoey/GoWAM/tree/main/robodojo) | `checkpoints/robodojo/` |

两个模型保存在 [WhitemainJoey/GoWAM](https://huggingface.co/WhitemainJoey/GoWAM) 的 `libero_plus/` 和 `robodojo/` 子目录中，分别使用 `model.pt` 和配套的 `dataset_stats.json`。在仓库根目录下载：

```bash
python scripts/download_models.py --benchmark libero-plus --output checkpoints/libero_plus_best
python scripts/download_models.py --benchmark robodojo --output checkpoints/robodojo
```

下载程序会检查文件大小和 SHA256。Wan VAE、文本编码器及 tokenizer 的准备方法见[模型说明](docs/MODELS.md)。

### 环境

两个 benchmark 分别使用独立环境。

**LIBERO-Plus — Python 3.11**

```bash
conda create -n gowam-libero python=3.11 -y
conda activate gowam-libero
pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
pip install -e '.[sim]'
```

安装固定版本 `4976dc30028e805ff8094b55501d532c48fec182` 的 [LIBERO-Plus](https://github.com/sylvestf/LIBERO-plus) 及仿真资源。系统依赖包括 EGL/OpenGL 和 ImageMagick/Wand，详见[评测说明](docs/REPRODUCE.md)。

**RoboDojo 策略 — Python 3.10**

```bash
conda create -n gowam-robodojo python=3.10 -y
conda activate gowam-robodojo
pip install -e './robodojo[policy]' --extra-index-url https://download.pytorch.org/whl/cu128
```

按 [RoboDojo 安装说明](https://robodojo-benchmark.com/doc/usage/install-and-download/) 准备 Isaac Sim 5.1 客户端环境和仿真资源。源码版本及适配器安装方法见 [RoboDojo 评测说明](docs/ROBODOJO.md)。

### 数据与训练

训练使用 LeRobot 数据、子任务标注和文本嵌入缓存。数据布局、初始化模型及启动命令见：

- [LIBERO 数据准备](docs/LIBERO_DATA.md)与[训练说明](training/README.md)
- [RoboDojo 数据准备](docs/ROBODOJO_DATA.md)与[训练说明](robodojo/README.md)

### 评测

在仓库根目录执行以下命令，将 `/path/to/...` 替换为本地路径。

**LIBERO-Plus**

```bash
# 单卡评测一个任务。
python scripts/evaluate.py --mode smoke \
  --checkpoint checkpoints/libero_plus_best/model.pt --wan-root /path/to/wan_models \
  --libero-root /path/to/LIBERO-plus --output /path/to/libero_smoke

# 八卡评测全部 10,030 项任务。
python scripts/evaluate.py --mode full \
  --checkpoint checkpoints/libero_plus_best/model.pt --wan-root /path/to/wan_models \
  --libero-root /path/to/LIBERO-plus --output /path/to/libero_full
```

全量评测生成 `comparison.json`；加 `--resume` 继续已中断的运行，复用完成的任务结果。CPU 文件检查与协议参数见[评测说明](docs/REPRODUCE.md)。

**RoboDojo**

先将策略适配器安装到自己的 RoboDojo 目录：

```bash
python robodojo/install_policy.py --robodojo-root /path/to/RoboDojo
```

再评测一个 episode：

```bash
python scripts/evaluate_robodojo.py --mode smoke \
  --robodojo-root /path/to/RoboDojo --model-dir checkpoints/robodojo \
  --wan-root /path/to/wan_models --policy-env gowam-robodojo --eval-env RoboDojo
```

全量评测改用 `--mode full --gpu-ids 0,1,2,3,4,5,6,7`。程序按各任务原生 episode 数执行54项配置，结果保存在 RoboDojo 目录中。环境配置及汇总命令见 [RoboDojo 评测说明](docs/ROBODOJO.md)。

### 结果

| Benchmark | 成功率（%） | 评测设置 |
|---|---:|---|
| LIBERO-Plus | **78.72** | 10,030项任务，每项一次 |
| RoboDojo | **7.25** | 五类能力成功率的均值，seed 0 |

LIBERO-Plus：Spatial **87.18**、Object **85.70**、Goal **72.83**、Long **69.75**。RoboDojo 覆盖42项任务、54项配置和2,100个 episode。逐任务数值及汇总位于 `reference_results/`。

### 目录

| 目录 | 内容 |
|---|---|
| `src/fastwam/` | LIBERO-Plus 推理模型 |
| `training/` | LIBERO-Plus 训练模型与配方 |
| `robodojo/` | RoboDojo 模型、训练配方和策略适配器 |
| `experiments/libero/` | LIBERO-Plus 仿真接口与 worker |
| `scripts/` | 模型下载与评测命令 |
| `manifests/` | 模型校验值和评测参数 |
| `model_assets/` | 归一化统计 |
| `reference_results/` | 逐任务结果和汇总 |

### 致谢

项目基于 [FastWAM](https://github.com/yuantianyuan01/FastWAM)、[LIBERO-Plus](https://github.com/sylvestf/LIBERO-plus)、[RoboDojo](https://github.com/RoboDojo-Benchmark/RoboDojo) 和 [XPolicyLab](https://github.com/XPolicyLab/XPolicyLab)。许可见 [LICENSE](LICENSE) 和[第三方声明](THIRD_PARTY_NOTICES.md)。

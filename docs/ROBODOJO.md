# RoboDojo evaluation

## English

### Benchmark setup

Install Isaac Sim 5.1 and benchmark assets following the [RoboDojo guide](https://robodojo-benchmark.com/doc/usage/install-and-download/). Use the following checkout:

```bash
git clone --recursive https://github.com/RoboDojo-Benchmark/RoboDojo.git
cd RoboDojo
git checkout f57e1633ffed59761bc8e568cfe7530c4b33381c
git submodule update --init --recursive
```

From the GoWAM repository, install the adapter:

```bash
python robodojo/install_policy.py --robodojo-root /path/to/RoboDojo
```

This installs `XPolicyLab/policy/GoWAM` and the accompanying XPolicyLab support files. Replaced support files are saved under `.gowam_install_backup/` in the benchmark checkout.

### Protocol

| Setting | Value |
|---|---|
| Robot / action representation | `arx_x5` / absolute EE16 |
| Cameras | Head, left wrist, right wrist; RGB |
| Input layout | 256 × 416 T-shape |
| Action horizon / replan interval | 32 / 24 steps |
| Denoising steps / sigma shift | 10 / scheduler default 5 |
| Evaluation seed | 0 |
| Task configurations / episodes | 54 / 2,100 |
| Inference input | Current observation and task instruction |
| Output processing | Unit quaternions; grippers clipped to [0, 1] |

The 12 generalization tasks use 25 standard and 25 random episodes each. The other 30 tasks use 50 episodes each. The benchmark reports five capability means; the overall score is their arithmetic mean.

### Run

The README contains single-episode and full evaluation commands. `--policy-env` is the Python 3.10 policy environment name or path; `--eval-env` is the Isaac Sim Conda environment. Use `--gpu-ids` to select workers for a full run. Each worker runs one policy server and one simulator client.

Add `--check-only` to either command to check model files, Wan assets, benchmark sources, and the installed adapter on CPU. Full runs reuse completed configurations under the same `--run-id`.

Results are written under `RoboDojo/eval_result/` and `RoboDojo/smoke_results/`. From the GoWAM repository root, summarize a full run with:

```bash
python scripts/verify_robodojo_results.py \
  --summary /path/to/RoboDojo/smoke_results/gowam_robodojo_seed0.json \
  --output /path/to/comparison.json
```

Use the JSON summary matching your `--run-id`. The reference run uses seed 0; its numeric outcomes are in `reference_results/robodojo/`. For your own training checkpoint, use `--checkpoint-kind trained`, `--checkpoint`, and `--stats` as shown in [the training guide](../robodojo/README.md).

## 中文

### 环境准备

按 [RoboDojo 安装说明](https://robodojo-benchmark.com/doc/usage/install-and-download/) 配置 Isaac Sim 5.1 和仿真资源，使用上方 git 命令切换到指定版本并初始化子模块。然后在 GoWAM 仓库运行：

```bash
python robodojo/install_policy.py --robodojo-root /path/to/RoboDojo
```

此命令安装 `XPolicyLab/policy/GoWAM` 及配套的 XPolicyLab 支持文件。被替换的支持文件备份到 benchmark 目录下的 `.gowam_install_backup/`。

### 协议

使用 arx_x5 的绝对 EE16 动作。头部、左腕和右腕 RGB 图像拼成256 × 416的 T 形输入。每次预测32步、执行24步，去噪10步，sigma shift 使用 scheduler 默认值5，评测 seed 为0。推理输入为当前观测和任务指令；输出四元数归一化，夹爪截断到 [0, 1]。

12项泛化任务各运行25个标准和25个随机 episode，其余30项任务各运行50个 episode，共54项配置、2,100个 episode。总成绩是五类能力成功率的算术平均。

### 运行与汇总

README 提供单 episode 和全量命令。`--policy-env` 填 Python 3.10策略环境名或路径，`--eval-env` 填 Isaac Sim 的 Conda 环境名。全量评测通过 `--gpu-ids` 选择 worker，每个 worker 运行一个策略服务和一个仿真客户端。

加 `--check-only` 可在 CPU 上检查模型文件、Wan 资源、benchmark 源码和已安装适配器。同一 `--run-id` 的全量运行会复用完成的配置。

结果位于 RoboDojo 的 `eval_result/` 和 `smoke_results/` 中。在 GoWAM 根目录运行上方 `verify_robodojo_results.py` 命令，将 summary 路径中的文件名对应到本次 `--run-id`。参考结果使用 seed 0，数值文件位于 `reference_results/robodojo/`。评测自己的训练权重时使用 `--checkpoint-kind trained`，通过 `--checkpoint` 和 `--stats` 指定配套文件，完整命令见[训练说明](../robodojo/README.md)。

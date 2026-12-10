# LIBERO-Plus evaluation

## English

### Environment

| Component | Version |
|---|---|
| Python | 3.11.10 |
| PyTorch / torchvision | 2.7.1 / 0.22.1 |
| NumPy | 1.26.4 |
| MuJoCo | 3.3.2 |
| robosuite | 1.4.0 |
| bddl | 1.0.1 |
| LIBERO-Plus | `4976dc30028e805ff8094b55501d532c48fec182` |

Install this repository with `pip install -e '.[sim]'`. Follow the [LIBERO-Plus installation guide](https://github.com/sylvestf/LIBERO-plus) to prepare its environment and resources. The required directories are `libero/libero/assets`, `bddl_files`, and `init_files`. EGL/OpenGL and ImageMagick/Wand are system dependencies.

### Protocol

| Setting | Value |
|---|---|
| Tasks: Spatial / Object / Goal / Long | 2,402 / 2,518 / 2,591 / 2,519 |
| Trials per task | 1 |
| Training / evaluation seed | 42 / 10,000 |
| Instruction | BDDL language instruction |
| Observation | Two RGB cameras, 224 × 448 combined |
| Action horizon / replan interval | 32 / 10 steps |
| Denoising steps / sigma shift | 10 / 5 |
| Initial wait | 30 steps |
| Episode limit: short / long tasks | 600 / 700 steps |
| Gripper | Binarized |
| Inference | Action-only, current observation |
| RNG mode | Global per worker |

Total success rate is the number of successful tasks divided by 10,030.

### Commands

Use `scripts/evaluate.py` from the repository root. The README provides complete commands for CPU preflight, one-GPU single-task evaluation, and eight-GPU full evaluation.

- `--checkpoint`: GoWAM checkpoint file.
- `--checkpoint-kind trained`: evaluate a checkpoint from your own F training run; provide its normalization file with `--stats`.
- `--stats`: normalization file; defaults to the included statistics.
- `--wan-root`: Wan model assets.
- `--libero-root`: LIBERO-Plus source and resources.
- `--output`: a separate evaluation output directory.
- `--resume`: start evaluation workers and reuse completed task results in that output.

To summarize a completed full evaluation:

```bash
python scripts/verify_results.py --results /path/to/full_output \
  --output /path/to/full_output/comparison.json
```

The report contains per-suite task counts, total success rate, and task-level differences from `reference_results/libero_plus_best/tasks.csv`.

## 中文

### 环境

组件版本见上方环境表。使用 `pip install -e '.[sim]'` 安装本仓库，按 LIBERO-Plus 上游说明准备环境及 `assets`、`bddl_files`、`init_files`。系统依赖包括 EGL/OpenGL 和 ImageMagick/Wand。

### 评测协议

Spatial、Object、Goal、Long 分别包含 2,402、2,518、2,591、2,519 项任务，每项执行一次。训练 seed 为42，评测 seed 为10,000。其余参数见英文部分的协议表；Total 为成功任务数除以10,030。

### 命令

在仓库根目录使用 `scripts/evaluate.py`，README 提供预检、单任务评测和全量评测的完整命令。

- `--checkpoint`：GoWAM 权重。
- `--checkpoint-kind trained`：评测自己的 F 训练权重，同时用 `--stats` 指定该次训练保存的归一化文件。
- `--stats`：归一化文件，默认使用仓库附带文件。
- `--wan-root`：Wan 模型资源目录。
- `--libero-root`：LIBERO-Plus 源码和仿真资源目录。
- `--output`：独立评测输出目录。
- `--resume`：启动评测 worker，复用该目录中已经完成的任务结果。

完成全量评测后，用上方 `verify_results.py` 命令生成汇总，查看各套任务数、总成功率和与参考逐任务结果的差异。

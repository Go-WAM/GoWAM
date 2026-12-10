# LIBERO-Plus evaluation


## Environment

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

## Protocol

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

## Commands

Use `scripts/evaluate.py` from the repository root. The README provides one-GPU single-task and eight-GPU full evaluation commands. Add `--check-only` to either command for CPU file checks.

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

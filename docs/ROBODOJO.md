# RoboDojo evaluation


## Benchmark setup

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

## Protocol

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

The 12 generalization tasks use 25 standard and 25 random episodes each. The other 30 tasks use 50 episodes each. The benchmark reports both Score (0–100) and Success Rate (%). Score is the mean partial-completion score across episodes; success rate is the fraction of fully successful episodes. For each metric, average over tasks within each capability, then take the arithmetic mean of the five capability means. The reference results are **10.64 Score / 7.25% Success Rate**.

## Run

The README contains single-episode and full evaluation commands. `--policy-env` is the Python 3.10 policy environment name or path; `--eval-env` is the Isaac Sim Conda environment. Use `--gpu-ids` to select workers for a full run. Each worker runs one policy server and one simulator client.

Add `--check-only` to either command to check model files, Wan assets, benchmark sources, and the installed adapter on CPU. Full runs reuse completed configurations under the same `--run-id`.

Results are written under `RoboDojo/eval_result/` and `RoboDojo/smoke_results/`. From the GoWAM repository root, summarize a full run with:

```bash
python scripts/verify_robodojo_results.py \
  --summary /path/to/RoboDojo/smoke_results/gowam_robodojo_seed0.json \
  --output /path/to/comparison.json
```

Use the JSON summary matching your `--run-id`. This command summarizes success rates and compares them with the reference run. Per-episode scores are saved in each task’s `_result.json`; the upstream `scripts/internal/summarize_result.py` aggregates Score and Success Rate into `eval_result/RoboDojo/_summary.md`. The reference run uses seed 0; its per-configuration scores, success counts, and capability means are in `reference_results/robodojo/`. For your own training checkpoint, use `--checkpoint-kind trained`, `--checkpoint`, and `--stats` as shown in [the training guide](../robodojo/README.md).

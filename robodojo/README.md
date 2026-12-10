# RoboDojo training


The model combines subgoal supervision, a visual-memory cross-attention branch, and self-distillation. The resolved recipe is `configs/train.yaml`.

## Data

Use the official EE16 dataset `data/RoboDojo_ee_lerobot_v30_video` (LeRobot v3.0, 25 FPS). [Data preparation](../docs/ROBODOJO_DATA.md) provides the pinned download, field layout, and complete annotation JSONL schema. Build the training view:

```bash
python scripts/robodojo/build_robodojo_view.py --source /path/to/robodojo_data/data/RoboDojo_ee_lerobot_v30_video \
  --annotations /path/to/labels.jsonl --out /path/to/training_view
```

Each annotation record contains `episode_index`, `task_index`, and `segments`; each segment has episode-relative `start`/`end` times and a `skill` description. Obtain `task_index` by matching the episode instruction to `meta/tasks.parquet`. The view stores frame-indexed annotations in `meta/subtask_frame.jsonl`; images and actions are read from the source dataset. After setting the paths below, build text-history windows and normalization statistics:

```bash
PYTHONPATH=src python scripts/robodojo/build_history_text_window.py \
  "$GOWAM_TRAIN_DATA/meta" \
  "$DIFFSYNTH_MODEL_BASE_PATH/Wan-AI/Wan2.1-T2V-1.3B/google/umt5-xxl"
PYTHONPATH=src python scripts/robodojo/compute_stats.py --out "$GOWAM_STATS"
```

Each data preparation script provides `--help` for its arguments.

Set the following environment variables:

| Variable | Contents |
|---|---|
| `GOWAM_TRAIN_DATA` | Training view directory |
| `GOWAM_ANNOTATIONS` | `meta/subtask_frame.jsonl` |
| `GOWAM_HISTORY_TEXT` | Text-history window JSON |
| `GOWAM_STATS` | Normalization JSON |
| `GOWAM_TEXT_CACHE` | Cached text embeddings |
| `GOWAM_TRAIN_OUTPUT` | Training output directory |
| `DIFFSYNTH_MODEL_BASE_PATH` | Wan initialization assets |

## Training

Install the training extra with `pip install -e '.[train]'` from this `robodojo` directory. Prepare the full Wan2.2 video DiT shards, VAE, text encoder, and tokenizer under `DIFFSYNTH_MODEL_BASE_PATH`. Generate the ActionDiT initialization and text cache from this directory:

```bash
PYTHONPATH=src python scripts/preprocess_action_dit_backbone.py \
  --model-config configs/model.yaml \
  --output checkpoints/ActionDiT_linear_interp_Wan22_alphascale_1024hdim.pt \
  --device cuda --dtype bfloat16 --apply-alpha-scaling true
PYTHONPATH=src python scripts/precompute_text_embeds.py
```

On each of four 8-GPU nodes, set `NODE_RANK` to 0–3 and `MASTER_ADDR` to the first node. From this directory:

```bash
PYTHONPATH=src python -m accelerate.commands.launch \
  --config_file scripts/accelerate_configs/accelerate_zero1_ds.yaml \
  --num_machines 4 --num_processes 32 --machine_rank "$NODE_RANK" \
  --deepspeed_multinode_launcher standard --same_network \
  --main_process_ip "$MASTER_ADDR" --main_process_port 29710 scripts/train.py
```

The recipe uses 4 samples per GPU, one accumulation step, a global batch of 128, 10 epochs, learning rate 1e-4, and distillation weight 0.5. 


## Evaluate a training checkpoint

Use a checkpoint and normalization file saved by the same run. From the GoWAM repository root:

```bash
python scripts/evaluate_robodojo.py --checkpoint-kind trained --mode full \
  --model-dir /path/to/train_run \
  --checkpoint /path/to/train_run/checkpoints/weights/step_010000.pt \
  --stats /path/to/train_run/dataset_stats.json \
  --robodojo-root /path/to/RoboDojo --wan-root /path/to/wan_models \
  --policy-env gowam-robodojo --eval-env RoboDojo --run-id my_model_seed0
```

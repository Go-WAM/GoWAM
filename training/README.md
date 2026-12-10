# Training


The training model combines a visual-memory cross-attention branch with shared-weight video/action distillation. Model code is in `src/fastwam/models/wan22/fastwam.py`; the training configuration is `configs/train.yaml`.

## Data and model paths

Use the LeRobot v2.0, 10 FPS `physical-intelligence/libero` dataset. [Data preparation](../docs/LIBERO_DATA.md) provides its pinned download, field and gripper conventions, annotation examples, and preparation commands.

Set these environment variables before launching training:

| Variable | Contents |
|---|---|
| `GOWAM_TRAIN_DATA` | physical-intelligence/libero dataset |
| `GOWAM_TEXT_CACHE` | Text embedding cache |
| `GOWAM_ANNOTATIONS` | Subtask annotations, `subtask_frame.jsonl` |
| `GOWAM_STATS` | Action/state normalization file |
| `GOWAM_TRAIN_OUTPUT` | Training output directory |
| `DIFFSYNTH_MODEL_BASE_PATH` | Wan initialization assets |

Install the training dependencies with `pip install -e '.[train]'` from the repository root. Prepare the full Wan2.2 video DiT shards, VAE, text encoder, and tokenizer under `DIFFSYNTH_MODEL_BASE_PATH`. From this `training` directory, generate the ActionDiT initialization and text cache:

```bash
PYTHONPATH=src python scripts/preprocess_action_dit_backbone.py \
  --model-config configs/model.yaml \
  --output checkpoints/ActionDiT_linear_interp_Wan22_alphascale_1024hdim.pt \
  --device cuda --dtype bfloat16 --apply-alpha-scaling true
PYTHONPATH=src python scripts/precompute_text_embeds.py
```

## Launch

From this `training` directory:

```bash
PYTHONPATH=src python -m accelerate.commands.launch \
  --config_file scripts/accelerate_configs/accelerate_zero1_ds.yaml \
  --num_processes 8 --main_process_port 29710 \
  scripts/train.py
```

The configuration uses 4 samples per GPU, 4 gradient accumulation steps, a global batch of 128, and 10 epochs. 


## Evaluate a training checkpoint

Use a checkpoint and normalization file saved by the same run. From the GoWAM repository root:

```bash
python scripts/evaluate.py --checkpoint-kind trained --mode full \
  --checkpoint /path/to/train_run/checkpoints/weights/step_010000.pt \
  --stats /path/to/train_run/dataset_stats.json --wan-root /path/to/wan_models \
  --libero-root /path/to/LIBERO-plus --output /path/to/evaluation
```

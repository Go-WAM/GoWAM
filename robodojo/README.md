# RoboDojo training

## English

The model combines subgoal supervision, a visual-memory cross-attention branch, and self-distillation. The resolved recipe is `configs/train.yaml`.

### Data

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

### Training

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


### Evaluate a training checkpoint

Use a checkpoint and normalization file saved by the same run. From the GoWAM repository root:

```bash
python scripts/evaluate_robodojo.py --checkpoint-kind trained --mode full \
  --model-dir /path/to/train_run \
  --checkpoint /path/to/train_run/checkpoints/weights/step_010000.pt \
  --stats /path/to/train_run/dataset_stats.json \
  --robodojo-root /path/to/RoboDojo --wan-root /path/to/wan_models \
  --policy-env gowam-robodojo --eval-env RoboDojo --run-id my_model_seed0
```

## 中文

模型结合子目标监督、视觉记忆交叉注意力和自蒸馏，展开后的训练配方位于 `configs/train.yaml`。

### 数据

使用官方 EE16 数据 `data/RoboDojo_ee_lerobot_v30_video`（LeRobot v3.0、25 FPS），固定下载版本、字段及完整标注 JSONL 示例见[数据准备说明](../docs/ROBODOJO_DATA.md)。用上方命令建立训练视图。每行标注包含 `episode_index`、`task_index` 和 `segments`；通过轨迹指令在 `meta/tasks.parquet` 中查到 `task_index`，每段包含相对 episode 起点的 `start`、`end` 秒数及 `skill` 描述。视图中带帧索引的标注位于 `meta/subtask_frame.jsonl`，图像和动作从原数据读取。

按上表设置数据、标注、历史文本、统计、缓存、输出及 Wan 模型路径，然后运行上方 `build_history_text_window.py` 和 `compute_stats.py` 命令生成历史窗口及归一化文件。数据准备脚本的参数见各自的 `--help`。

### 训练

在本 `robodojo` 目录运行 `pip install -e '.[train]'` 安装训练依赖，并在 `DIFFSYNTH_MODEL_BASE_PATH` 下准备完整的 Wan2.2 视频 DiT 分片、VAE、文本编码器和 tokenizer。然后生成 ActionDiT 初始化和文本缓存：

```bash
PYTHONPATH=src python scripts/preprocess_action_dit_backbone.py \
  --model-config configs/model.yaml \
  --output checkpoints/ActionDiT_linear_interp_Wan22_alphascale_1024hdim.pt \
  --device cuda --dtype bfloat16 --apply-alpha-scaling true
PYTHONPATH=src python scripts/precompute_text_embeds.py
```

在四台8卡机器上分别设置 NODE_RANK（0至3）和 MASTER_ADDR（首台机器地址），在本目录执行上方 accelerate 命令。配方使用32卡、每卡batch4、累积1次、全局batch128、10个epoch、学习率1e-4，蒸馏权重0.5。

### 评测训练权重

使用同一训练运行保存的 checkpoint 和归一化文件，在 GoWAM 仓库根目录执行：

```bash
python scripts/evaluate_robodojo.py --checkpoint-kind trained --mode full \
  --model-dir /path/to/train_run \
  --checkpoint /path/to/train_run/checkpoints/weights/step_010000.pt \
  --stats /path/to/train_run/dataset_stats.json \
  --robodojo-root /path/to/RoboDojo --wan-root /path/to/wan_models \
  --policy-env gowam-robodojo --eval-env RoboDojo --run-id my_model_seed0
```

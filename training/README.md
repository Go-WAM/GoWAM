# Training

## English

The training model combines a visual-memory cross-attention branch with shared-weight video/action distillation. Model code is in `src/fastwam/models/wan22/fastwam.py`; the training configuration is `configs/train.yaml`.

### Data and model paths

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

### Launch

From this `training` directory:

```bash
PYTHONPATH=src python -m accelerate.commands.launch \
  --config_file scripts/accelerate_configs/accelerate_zero1_ds.yaml \
  --num_processes 8 --main_process_port 29710 \
  scripts/train.py
```

The configuration uses 4 samples per GPU, 4 gradient accumulation steps, a global batch of 128, and 10 epochs. 


### Evaluate a training checkpoint

Use a checkpoint and normalization file saved by the same run. From the GoWAM repository root:

```bash
python scripts/evaluate.py --checkpoint-kind trained --mode full \
  --checkpoint /path/to/train_run/checkpoints/weights/step_010000.pt \
  --stats /path/to/train_run/dataset_stats.json --wan-root /path/to/wan_models \
  --libero-root /path/to/LIBERO-plus --output /path/to/evaluation
```

## 中文

训练模型结合视觉记忆交叉注意力和共享权重的视频/动作蒸馏。模型代码位于 `src/fastwam/models/wan22/fastwam.py`，训练配置位于 `configs/train.yaml`。

### 数据与模型路径

使用 LeRobot v2.0、10 FPS 的 `physical-intelligence/libero` 数据。[数据准备说明](../docs/LIBERO_DATA.md)提供固定下载版本、字段与夹爪约定、标注示例及准备命令。

按上表设置训练数据、文本缓存、子任务标注、归一化文件、输出目录和 Wan 初始化资源。在仓库根目录运行 `pip install -e '.[train]'` 安装训练依赖，并在 `DIFFSYNTH_MODEL_BASE_PATH` 下准备完整的 Wan2.2 视频 DiT 分片、VAE、文本编码器和 tokenizer。进入本 `training` 目录生成 ActionDiT 初始化和文本缓存：

```bash
PYTHONPATH=src python scripts/preprocess_action_dit_backbone.py \
  --model-config configs/model.yaml \
  --output checkpoints/ActionDiT_linear_interp_Wan22_alphascale_1024hdim.pt \
  --device cuda --dtype bfloat16 --apply-alpha-scaling true
PYTHONPATH=src python scripts/precompute_text_embeds.py
```

### 启动

进入 `training` 目录执行上方命令。配置使用8卡、每卡batch4、累积4次，全局batch128，共10个epoch。

### 评测训练权重

使用同一训练运行保存的 checkpoint 和归一化文件，在 GoWAM 仓库根目录执行：

```bash
python scripts/evaluate.py --checkpoint-kind trained --mode full \
  --checkpoint /path/to/train_run/checkpoints/weights/step_010000.pt \
  --stats /path/to/train_run/dataset_stats.json --wan-root /path/to/wan_models \
  --libero-root /path/to/LIBERO-plus --output /path/to/evaluation
```

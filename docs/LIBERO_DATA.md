# LIBERO training data

## English

### Dataset

Use [physical-intelligence/libero](https://huggingface.co/datasets/physical-intelligence/libero), revision `a4336d589d589045d1c56423ffdf3b88a0e19b1f`: LeRobot v2.0, 10 FPS, 1,693 episodes, 273,465 frames, and 40 tasks. This dataset combines Spatial, Object, Goal, and Long demonstrations. Its metadata checksums are listed in `manifests/libero_training_data.json`.

Download with the Hugging Face library:

```bash
python - <<'PY'
from huggingface_hub import snapshot_download
snapshot_download(
    repo_id="physical-intelligence/libero",
    repo_type="dataset",
    revision="a4336d589d589045d1c56423ffdf3b88a0e19b1f",
    local_dir="/path/to/physical_libero",
)
PY
```

Directory layout:

```text
physical_libero/
  meta/info.json
  meta/episodes.jsonl
  meta/tasks.jsonl
  meta/stats.json
  data/chunk-000/episode_000000.parquet
  data/chunk-000/episode_000001.parquet
  ...
```

Images are embedded in the parquet records. The training loader reads the following fields:

| Field | Format |
|---|---|
| `image` | External-camera RGB, 256 × 256 |
| `wrist_image` | Wrist-camera RGB, 256 × 256 |
| `state` | 8 values: EEF XYZ, axis-angle, two gripper joint positions |
| `actions` | 7 values: XYZ delta, rotation delta, gripper |
| `episode_index`, `frame_index` | Episode and frame indices |
| `task_index` | Instruction index into `meta/tasks.jsonl` |

`PhysicalLiberoTransform` keeps the state ordering and converts the action gripper in memory with `g = 1 - clip(g_source, 0, 1)`. The source OpenVLA convention uses -1 for open and +1 for close; the model uses 1 for open and 0 for close. Keep the downloaded values unchanged. The image processor produces two 224 × 224 camera views, concatenated horizontally to 224 × 448.

### Subtask annotations

For each episode, use the parquet `frame_index` column, the episode length in `meta/episodes.jsonl`, and the corresponding task instruction to label contiguous subtask segments. Give each segment a short action description. Save one JSON record per episode in `segments.jsonl`, with `start` and `end` in seconds and a `description` for each segment.

Example for a 100-frame episode at 10 FPS:

```json
{"episode_index":0,"segments":[{"start":0.0,"end":4.0,"description":"pick up the object"},{"start":4.0,"end":10.0,"description":"place the object in the target"}]}
```

From the `training` directory, convert the time segments to the loader's frame-indexed format:

```bash
python scripts/prepare_annotations.py --dataset /path/to/physical_libero \
  --segments /path/to/segments.jsonl --output /path/to/annotations/subtask_frame.jsonl
```

The output uses half-open frame intervals and records the dataset FPS and episode length:

```json
{"source_fps":10.0,"length":100,"segments":[{"start":0.0,"end":4.0,"description":"pick up the object","start_frame":0,"end_frame":40},{"start":4.0,"end":10.0,"description":"place the object in the target","start_frame":40,"end_frame":100}],"episode_index":0}
```

Segments cover every frame from 0 to the episode length. The preparation tool checks episode coverage, times, frame boundaries, and descriptions. To check an existing frame-indexed file:

```bash
python scripts/prepare_annotations.py --dataset /path/to/physical_libero \
  --segments /path/to/annotations/subtask_frame.jsonl --check-only
```

### Configure training

Set `GOWAM_TRAIN_DATA` to the downloaded dataset and `GOWAM_ANNOTATIONS` to the prepared JSONL. Use the included `model_assets/libero_plus_best/dataset_stats.json` as `GOWAM_STATS` for this recipe. It contains statistics for the transformed action/state representation. Set `GOWAM_TEXT_CACHE` to a separate cache directory and `GOWAM_TRAIN_OUTPUT` to the run directory, then follow [the training guide](../training/README.md) to prepare model initialization, text embeddings, and launch training.

## 中文

### 数据集

使用 [physical-intelligence/libero](https://huggingface.co/datasets/physical-intelligence/libero)，固定版本为 `a4336d589d589045d1c56423ffdf3b88a0e19b1f`。数据格式为 LeRobot v2.0，10 FPS，共1,693个 episode、273,465帧、40项任务，包含 Spatial、Object、Goal 和 Long 的示范轨迹。用上方 Hugging Face 命令下载；元数据校验值见 `manifests/libero_training_data.json`。

目录包含 `meta/info.json`、`episodes.jsonl`、`tasks.jsonl`、`stats.json` 和按 episode 保存的 parquet 文件，图像直接嵌入 parquet。

| 字段 | 格式 |
|---|---|
| `image` | 外部相机 RGB，256 × 256 |
| `wrist_image` | 腕部相机 RGB，256 × 256 |
| `state` | 8维：末端 XYZ、轴角、两个夹爪关节位置 |
| `actions` | 7维：XYZ 增量、旋转增量、夹爪 |
| `episode_index`、`frame_index` | 轨迹和帧索引 |
| `task_index` | `meta/tasks.jsonl` 中的指令索引 |

`PhysicalLiberoTransform` 保留状态顺序，在内存中按 `g = 1 - clip(g_source, 0, 1)` 转换动作夹爪。源 OpenVLA 数据用 -1表示打开、+1表示闭合；模型使用1表示打开、0表示闭合。下载数据保持原值，由 loader 完成转换。图像处理生成两幅224 × 224相机图像，水平拼接为224 × 448。

### 子任务标注

读取 `meta/episodes.jsonl` 中的轨迹编号和长度，按 parquet 的 `frame_index` 及对应任务指令，为每条轨迹划分连续子任务，分别写出简短动作描述。保存为 `segments.jsonl`，每个 episode 一行，包含 `episode_index` 和 `segments`；每段的 `start`、`end` 以秒为单位，`description` 为动作描述。上方示例是一条10 FPS、100帧的轨迹，分为0–4秒和4–10秒两段。

进入 `training` 目录，使用上方 `prepare_annotations.py` 命令转换为 `subtask_frame.jsonl`。输出记录 `source_fps`、`length`，并为各段补充左闭右开的 `start_frame` 和 `end_frame`；每条轨迹从第0帧连续覆盖到轨迹长度。

工具会检查 episode 覆盖、时间、边界及描述。已有逐帧标注可用上方 `--check-only` 命令检查。

### 配置训练

将 `GOWAM_TRAIN_DATA` 指向下载的数据，`GOWAM_ANNOTATIONS` 指向准备好的 JSONL。本配方的 `GOWAM_STATS` 使用仓库附带的 `model_assets/libero_plus_best/dataset_stats.json`，对应转换后的动作和状态。另设独立的 `GOWAM_TEXT_CACHE` 缓存目录及 `GOWAM_TRAIN_OUTPUT` 输出目录，再按[训练说明](../training/README.md)准备模型初始化、文本缓存并启动训练。

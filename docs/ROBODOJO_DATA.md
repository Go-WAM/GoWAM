# RoboDojo training data

## English

### Dataset

Use the EE16 dataset [RoboDojo-Benchmark/RoboDojo](https://huggingface.co/datasets/RoboDojo-Benchmark/RoboDojo/tree/main/data/RoboDojo_ee_lerobot_v30_video), directory `data/RoboDojo_ee_lerobot_v30_video`, revision `7289160159f99f9a65d3dc56921b053e14676326`. It uses LeRobot v3.0 at 25 FPS, with 3,500 episodes, 1,856,102 frames, and 35 training tasks.

```bash
python - <<'PYCODE'
from huggingface_hub import snapshot_download
snapshot_download(
    repo_id="RoboDojo-Benchmark/RoboDojo",
    repo_type="dataset",
    revision="7289160159f99f9a65d3dc56921b053e14676326",
    allow_patterns=["data/RoboDojo_ee_lerobot_v30_video/**"],
    local_dir="/path/to/robodojo_data",
)
PYCODE
```

The source directory passed to the view builder is `/path/to/robodojo_data/data/RoboDojo_ee_lerobot_v30_video`. It contains:

```text
meta/info.json
meta/tasks.parquet
meta/episodes/chunk-000/file-000.parquet
data/chunk-000/file-000.parquet
videos/observation.images.cam_high/chunk-000/file-000.mp4
videos/observation.images.cam_left_wrist/chunk-000/file-000.mp4
videos/observation.images.cam_right_wrist/chunk-000/file-000.mp4
...
```

Both `action` and `observation.state` have 16 values: left EEF XYZ, quaternion WXYZ, gripper, then the same eight values for the right arm. The three cameras are `observation.images.cam_high`, `observation.images.cam_left_wrist`, and `observation.images.cam_right_wrist`. The view records packed-video offsets for each episode; the loader reads the source frames and builds the 256 × 416 T-shape input.

### Subtask labels

Create `labels.jsonl` with one record per dataset episode. Required fields:

| Field | Contents |
|---|---|
| `episode_index` | Global episode index from `meta/episodes/chunk-*/file-*.parquet` |
| `task_index` | Integer task index corresponding to that episode's instruction in `meta/tasks.parquet` |
| `segments` | Contiguous subtask segments |
| `segments[].start`, `segments[].end` | Half-open times in seconds relative to the episode start |
| `segments[].skill` | Nonempty subtask description |

`meta/tasks.parquet` uses instruction strings as its pandas index and stores the integer in its `task_index` column. Episode metadata has `episode_index`, `length`, and a `tasks` list. Match `tasks[0]` to the task table to obtain each annotation's `task_index`. The task instruction used for training is read from this metadata.

Example for a 250-frame episode at 25 FPS with episode index 0 and task index 0:

```json
{"episode_index":0,"task_index":0,"segments":[{"start":0.0,"end":4.0,"skill":"pick up the object","use":"success"},{"start":4.0,"end":10.0,"skill":"place the object in the target","use":"success"}]}
```

Segments start at frame 0 and cover the episode through `length / 25` seconds. The builder converts times to frames with `round(time * fps)`. Optional `use` values are copied to the output annotation metadata.

### Build the training view

From GoWAM's `robodojo` directory:

```bash
python scripts/robodojo/build_robodojo_view.py \
  --source /path/to/robodojo_data/data/RoboDojo_ee_lerobot_v30_video \
  --annotations /path/to/labels.jsonl --out /path/to/training_view
```

The view contains `meta/source.json`, `episodes.jsonl`, `tasks.jsonl`, and `subtask_frame.jsonl`. It references the raw data and videos by path. Set `GOWAM_TRAIN_DATA` to this view, `GOWAM_ANNOTATIONS` to its `meta/subtask_frame.jsonl`, `GOWAM_HISTORY_TEXT` to `meta/history_text_window.json`, and `GOWAM_STATS` to the normalization output path. Follow [the training guide](../robodojo/README.md) to generate history windows, statistics, initialization weights, and the text cache.

## 中文

### 数据集

使用官方 [RoboDojo-Benchmark/RoboDojo 的 EE16 数据](https://huggingface.co/datasets/RoboDojo-Benchmark/RoboDojo/tree/main/data/RoboDojo_ee_lerobot_v30_video)，目录为 `data/RoboDojo_ee_lerobot_v30_video`，固定版本 `7289160159f99f9a65d3dc56921b053e14676326`。数据格式为 LeRobot v3.0、25 FPS，包含3,500个 episode、1,856,102帧、35项训练任务。上方下载命令只获取这一目录。

传给 view builder 的源目录是 `/path/to/robodojo_data/data/RoboDojo_ee_lerobot_v30_video`，包含 `meta/info.json`、`meta/tasks.parquet`、分片的 episode 元数据、数据 parquet 和三个相机的视频。

`action` 与 `observation.state` 均为16维：左臂末端 XYZ、四元数 WXYZ、夹爪，再接右臂的同样8维。相机键为 `observation.images.cam_high`、`observation.images.cam_left_wrist`、`observation.images.cam_right_wrist`。训练视图记录每条轨迹在打包视频中的偏移，loader 读取原帧并拼成256 × 416的 T 形输入。

### 子任务标注

准备 `labels.jsonl`，数据集的每个 episode 一行，必填字段如下：

| 字段 | 内容 |
|---|---|
| `episode_index` | `meta/episodes/chunk-*/file-*.parquet` 中的全局轨迹编号 |
| `task_index` | 该轨迹指令在 `meta/tasks.parquet` 中对应的整数任务编号 |
| `segments` | 连续子任务段 |
| `segments[].start`、`segments[].end` | 相对本 episode 起点的秒数，采用左闭右开区间 |
| `segments[].skill` | 非空子任务描述 |

`meta/tasks.parquet` 的 pandas 索引为任务指令，`task_index` 列为整数编号；episode 元数据包含 `episode_index`、`length` 和 `tasks`。用 `tasks[0]` 匹配任务表，取得该条标注的 `task_index`。训练任务指令从官方元数据读取。

以下是一条25 FPS、250帧的示例，轨迹编号与任务编号均为0：

```json
{"episode_index":0,"task_index":0,"segments":[{"start":0.0,"end":4.0,"skill":"pick up the object","use":"success"},{"start":4.0,"end":10.0,"skill":"place the object in the target","use":"success"}]}
```

各段从第0帧连续覆盖到 episode 结束，即 `length / 25` 秒。builder 按 `round(time * fps)` 换算帧索引；可选的 `use` 字段会保留到输出标注的元数据中。

### 建立训练视图

在 GoWAM 的 `robodojo` 目录运行上方 `build_robodojo_view.py` 命令。输出视图包含 `meta/source.json`、`episodes.jsonl`、`tasks.jsonl` 和 `subtask_frame.jsonl`，通过路径引用原数据及视频。

将 `GOWAM_TRAIN_DATA` 指向视图，`GOWAM_ANNOTATIONS` 指向其中的 `meta/subtask_frame.jsonl`，`GOWAM_HISTORY_TEXT` 指向 `meta/history_text_window.json`，`GOWAM_STATS` 设为归一化文件输出路径，再按[训练说明](../robodojo/README.md)生成历史窗口、归一化统计、初始化权重及文本缓存。

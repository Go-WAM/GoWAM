# RoboDojo training data


## Dataset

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

## Subtask labels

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

## Build the training view

From GoWAM's `robodojo` directory:

```bash
python scripts/robodojo/build_robodojo_view.py \
  --source /path/to/robodojo_data/data/RoboDojo_ee_lerobot_v30_video \
  --annotations /path/to/labels.jsonl --out /path/to/training_view
```

The view contains `meta/source.json`, `episodes.jsonl`, `tasks.jsonl`, and `subtask_frame.jsonl`. It references the raw data and videos by path. Set `GOWAM_TRAIN_DATA` to this view, `GOWAM_ANNOTATIONS` to its `meta/subtask_frame.jsonl`, `GOWAM_HISTORY_TEXT` to `meta/history_text_window.json`, and `GOWAM_STATS` to the normalization output path. Follow [the training guide](../robodojo/README.md) to generate history windows, statistics, initialization weights, and the text cache.

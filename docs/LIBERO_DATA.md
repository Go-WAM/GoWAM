# LIBERO training data


## Dataset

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

## Subtask annotations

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

## Configure training

Set `GOWAM_TRAIN_DATA` to the downloaded dataset and `GOWAM_ANNOTATIONS` to the prepared JSONL. Use the included `model_assets/libero_plus_best/dataset_stats.json` as `GOWAM_STATS` for this recipe. It contains statistics for the transformed action/state representation. Set `GOWAM_TEXT_CACHE` to a separate cache directory and `GOWAM_TRAIN_OUTPUT` to the run directory, then follow [the training guide](../training/README.md) to prepare model initialization, text embeddings, and launch training.

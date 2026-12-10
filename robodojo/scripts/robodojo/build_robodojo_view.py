"""Build the RoboDojo metadata view consumed by the FastWAM loader.

Inputs:
  * raw LeRobot v3.0 dataset (state/action parquet, packed AV1 mp4s, meta)
  * subtask annotations (labels.jsonl)

The view directory only holds small derived metadata:
  meta/info.json            copy of the source info.json
  meta/source.json          absolute source root + per-episode packed-file offsets
  meta/tasks.jsonl          task strings from meta/tasks.parquet
  meta/episodes.jsonl       episode_index / tasks / length
  meta/subtask_frame.jsonl  annotations converted to frame ranges
  meta/view_manifest.json   input hashes and conversion statistics

Annotation conversion: segments are half-open [start, end) in seconds at 25 Hz.
start_frame = round(start * fps), end_frame = round(end * fps); description is
the segment `skill` text. Task instructions always come from the official
tasks.parquet.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import pyarrow.parquet as pq

VIDEO_KEYS = (
    "observation.images.cam_high",
    "observation.images.cam_left_wrist",
    "observation.images.cam_right_wrist",
)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def write_jsonl(path: Path, rows):
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True)
    ap.add_argument("--annotations", required=True, help="labels.jsonl")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    src, out = Path(args.source).resolve(), Path(args.out).resolve()
    if out == src or src in out.parents:
        raise ValueError("view must live outside the read-only source tree")
    (out / "meta").mkdir(parents=True, exist_ok=True)

    info = json.loads((src / "meta/info.json").read_text())
    if info["codebase_version"] != "v3.0":
        raise ValueError(f"expected LeRobot v3.0, got {info['codebase_version']}")
    fps = int(info["fps"])

    tasks_df = pq.read_table(src / "meta/tasks.parquet").to_pandas()
    tasks = {int(i): str(t) for t, i in zip(tasks_df.index, tasks_df["task_index"])}
    if sorted(tasks) != list(range(info["total_tasks"])):
        raise ValueError("task_index values are not 0..total_tasks-1")

    ep_files = sorted((src / "meta/episodes").glob("chunk-*/file-*.parquet"))
    ep_df = __import__("pandas").concat([pq.read_table(f).to_pandas() for f in ep_files])
    ep_df = ep_df.sort_values("episode_index").reset_index(drop=True)
    if ep_df["episode_index"].tolist() != list(range(info["total_episodes"])):
        raise ValueError("episode_index values are not 0..total_episodes-1")

    task_text_to_index = {v: k for k, v in tasks.items()}
    episodes, source_eps = [], []
    expected_from = 0
    for row in ep_df.to_dict("records"):
        ep, length = int(row["episode_index"]), int(row["length"])
        ep_tasks = [str(t) for t in row["tasks"]]
        if len(ep_tasks) != 1 or ep_tasks[0] not in task_text_to_index:
            raise ValueError(f"episode {ep}: expected one known task, got {ep_tasks}")
        if int(row["dataset_from_index"]) != expected_from or int(row["dataset_to_index"]) - expected_from != length:
            raise ValueError(f"episode {ep}: non-contiguous global index range")
        expected_from += length
        videos = {}
        for key in VIDEO_KEYS:
            start = float(row[f"videos/{key}/from_timestamp"])
            end = float(row[f"videos/{key}/to_timestamp"])
            # Some cameras record one frame fewer than the state stream; the
            # loader clamps to the last decodable frame (`num_video_frames`).
            n_video = int(round((end - start) * fps))
            if n_video not in (length, length - 1) or abs((end - start) * fps - n_video) > 1e-3:
                raise ValueError(f"episode {ep} {key}: bounds {start}:{end} vs length {length}")
            videos[key] = dict(chunk_index=int(row[f"videos/{key}/chunk_index"]),
                               file_index=int(row[f"videos/{key}/file_index"]),
                               from_timestamp=start, num_video_frames=n_video)
        episodes.append(dict(episode_index=ep, tasks=ep_tasks, length=length))
        source_eps.append(dict(episode_index=ep, task_index=task_text_to_index[ep_tasks[0]],
                               data_chunk_index=int(row["data/chunk_index"]),
                               data_file_index=int(row["data/file_index"]),
                               dataset_from_index=int(row["dataset_from_index"]),
                               length=length, videos=videos))
    if expected_from != info["total_frames"]:
        raise ValueError("episode lengths do not sum to total_frames")
    lengths = {e["episode_index"]: e["length"] for e in episodes}

    # Convert annotations to per-frame subtask segments.
    ann_rows = [json.loads(l) for l in open(args.annotations, encoding="utf-8") if l.strip()]
    by_ep = {}
    for rec in ann_rows:
        ep = int(rec["episode_index"])
        if ep in by_ep:
            raise ValueError(f"duplicate annotation for episode {ep}")
        by_ep[ep] = rec
    if sorted(by_ep) != sorted(lengths):
        raise ValueError("annotations do not cover exactly the dataset episodes")
    frame_rows, n_seg, non_success, one_seg, task_mismatch = [], 0, 0, 0, 0
    for ep in sorted(by_ep):
        rec, length = by_ep[ep], lengths[ep]
        if int(rec["task_index"]) != source_eps[ep]["task_index"]:
            raise ValueError(f"episode {ep}: annotation task_index mismatch")
        if rec.get("task_instruction") not in (None, tasks[source_eps[ep]["task_index"]]):
            task_mismatch += 1
        segs = []
        prev = 0
        for s in rec["segments"]:
            start_f, end_f = int(round(float(s["start"]) * fps)), int(round(float(s["end"]) * fps))
            for name, sec, fr in (("start", s["start"], start_f), ("end", s["end"], end_f)):
                if abs(float(sec) * fps - fr) > 0.51:
                    raise ValueError(f"episode {ep}: {name} {sec}s is not on the {fps} Hz grid")
            if start_f != prev or not start_f < end_f <= length:
                raise ValueError(f"episode {ep}: gap/overlap/invalid segment {s.get('id')}")
            desc = str(s.get("skill") or "").strip()
            if not desc:
                raise ValueError(f"episode {ep}: empty skill text in {s.get('id')}")
            non_success += s.get("use") != "success"
            segs.append(dict(start=start_f / fps, end=end_f / fps, description=desc,
                             start_frame=start_f, end_frame=end_f, use=s.get("use")))
            prev = end_f
        if prev != length:
            raise ValueError(f"episode {ep}: segments end at {prev}, episode length {length}")
        n_seg += len(segs)
        one_seg += len(segs) == 1
        frame_rows.append(dict(source_fps=float(fps), length=length, segments=segs, episode_index=ep))

    (out / "meta/info.json").write_text(json.dumps(info, indent=2))
    write_jsonl(out / "meta/tasks.jsonl", [dict(task_index=i, task=tasks[i]) for i in sorted(tasks)])
    write_jsonl(out / "meta/episodes.jsonl", episodes)
    write_jsonl(out / "meta/subtask_frame.jsonl", frame_rows)
    (out / "meta/source.json").write_text(json.dumps(dict(
        source_root=str(src), data_path=info["data_path"], video_path=info["video_path"],
        video_keys=list(VIDEO_KEYS), fps=fps, episodes=source_eps)))
    manifest = dict(
        source_root=str(src),
        source_info_sha256=sha256(src / "meta/info.json"),
        source_tasks_sha256=sha256(src / "meta/tasks.parquet"),
        source_episode_meta_sha256={str(f.relative_to(src)): sha256(f) for f in ep_files},
        annotations=str(Path(args.annotations).resolve()),
        annotations_sha256=sha256(Path(args.annotations)),
        annotation_dataset_revision=sorted({r.get("dataset_revision") for r in ann_rows if r.get("dataset_revision")}),
        total_episodes=len(episodes), total_frames=expected_from, total_tasks=len(tasks), fps=fps,
        segments=n_seg, single_segment_episodes=one_seg, non_success_segments=non_success,
        annotation_task_text_differs_from_official=task_mismatch,
        outputs={p: sha256(out / "meta" / p) for p in
                 ("info.json", "tasks.jsonl", "episodes.jsonl", "subtask_frame.jsonl", "source.json")},
    )
    (out / "meta/view_manifest.json").write_text(json.dumps(manifest, indent=2))
    print(json.dumps({k: v for k, v in manifest.items() if k not in ("source_episode_meta_sha256", "outputs")}, indent=2))


if __name__ == "__main__":
    main()

"""Read-only LeRobot v3.0 reader for the RoboDojo metadata view.

The view directory (built by scripts/robodojo/build_robodojo_view.py) holds
only derived metadata; state/action parquet files and the packed AV1 videos
are read in place from the source root recorded in meta/source.json.

The returned items follow the same contract as ``LeRobotDataset.__getitem__``
for the keys FastWAM consumes:
  * non-video keys: tensors gathered at the clamped query indices
  * ``<key>_is_pad`` masks computed exactly like ``_get_query_indices``
  * video keys: uint8 [T, 3, H, W] frames decoded at the query indices
  * task / subtask description / video_source / video_time
Videos are decoded (PyAV, exact pts match) only for the distinct frames actually
requested; repeated query indices share one decoded frame.
"""
from __future__ import annotations

import json
from pathlib import Path

import datasets
import numpy as np
import pyarrow.parquet as pq
import torch

from .datasets.utils import get_delta_indices
from .datasets.video_utils import VideoFrame

_NON_VIDEO_COLUMNS = ("observation.state", "action", "timestamp", "frame_index",
                      "episode_index", "index", "task_index")


def _decode_exact(path: str, targets, tolerance_s: float):
    """Decode the frames whose pts equal ``targets`` (seconds), exactly.

    The source AV1 streams have a keyframe every 2 frames, so a backward seek
    per target is cheap. Decoding is single-threaded on purpose: frame-threaded
    dav1d is ~15x slower for this seek pattern. Frames are matched by pts and a
    mismatch raises instead of silently returning a neighbouring frame.
    """
    import av
    out = {}
    with av.open(path) as container:
        stream = container.streams.video[0]
        stream.codec_context.thread_count = 1
        for ts in targets:
            container.seek(int(round(ts / stream.time_base)), stream=stream, backward=True, any_frame=False)
            for frame in container.decode(stream):
                t = float(frame.pts * stream.time_base)
                if abs(t - ts) <= tolerance_s:
                    out[ts] = torch.from_numpy(frame.to_ndarray(format="rgb24")).permute(2, 0, 1)
                    break
                if t > ts + tolerance_s:
                    raise ValueError(f"{path}: no frame at pts {ts:.4f} (next decoded pts {t:.4f})")
            else:
                raise ValueError(f"{path}: stream ended before pts {ts:.4f}")
    return out


class RoboDojoV3Dataset(torch.utils.data.Dataset):
    def __init__(self, repo_id, root, meta, episodes=None, delta_timestamps=None,
                 tolerance_s=1e-4, subtask_video_sampling=None, **_unused):
        super().__init__()
        self.repo_id = repo_id
        self.root = Path(root)
        self.meta = meta
        self.tolerance_s = float(tolerance_s)
        self.during_training = True
        self.image_transforms = None
        source = json.loads((self.root / "meta/source.json").read_text())
        self.source_root = Path(source["source_root"])
        self.fps_value = int(source["fps"])
        if self.fps_value != int(meta.fps):
            raise ValueError("source.json fps does not match info.json")
        self.video_keys = list(source["video_keys"])
        self.video_path_template = source["video_path"]
        self.source_episodes = {int(e["episode_index"]): e for e in source["episodes"]}

        all_eps = sorted(self.source_episodes)
        self.episodes = list(episodes) if episodes is not None else all_eps
        if any(ep not in self.source_episodes for ep in self.episodes):
            raise ValueError("requested episode not present in RoboDojo view")

        self._load_tables(source)

        lengths = [self.source_episodes[ep]["length"] for ep in self.episodes]
        cum = np.cumsum([0] + lengths)
        self.episode_data_index = {"from": torch.LongTensor(cum[:-1]),
                                   "to": torch.LongTensor(cum[1:])}
        self._local_from = cum[:-1]
        self._local_to = cum[1:]
        self._src_from = np.asarray([self.source_episodes[ep]["dataset_from_index"] for ep in self.episodes])
        self._num_frames = int(cum[-1])

        self.subtask_video_sampler = None
        if subtask_video_sampling is not None:
            from ..subtask_video_sampler import SubtaskVideoSampler
            self.subtask_video_sampler = SubtaskVideoSampler(
                episodes=meta.episodes, fps=meta.fps, **subtask_video_sampling)

        self.delta_timestamps = delta_timestamps
        self.delta_indices = (get_delta_indices(delta_timestamps, self.fps_value)
                              if delta_timestamps is not None else None)

    # ------------------------------------------------------------------ data
    def _load_tables(self, source):
        files = sorted({(e["data_chunk_index"], e["data_file_index"]) for e in source["episodes"]})
        cols = {c: [] for c in _NON_VIDEO_COLUMNS}
        for chunk, file in files:
            path = self.source_root / source["data_path"].format(chunk_index=chunk, file_index=file)
            table = pq.read_table(path, columns=list(_NON_VIDEO_COLUMNS))
            for c in _NON_VIDEO_COLUMNS:
                col = table[c].combine_chunks()
                if c in ("observation.state", "action"):
                    width = len(col[0]) if len(col) else 0
                    arr = np.asarray(col.flatten(), dtype=np.float32).reshape(-1, width)
                else:
                    arr = col.to_numpy()
                cols[c].append(arr)
        self.arrays = {c: np.concatenate(v) for c, v in cols.items()}
        index = self.arrays["index"]
        if not np.array_equal(index, np.arange(len(index))):
            raise ValueError("source parquet rows are not ordered by global index")
        for ep, rec in self.source_episodes.items():
            s, n = rec["dataset_from_index"], rec["length"]
            if not (np.all(self.arrays["episode_index"][s:s + n] == ep)
                    and np.array_equal(self.arrays["frame_index"][s:s + n], np.arange(n))):
                raise ValueError(f"episode {ep}: parquet rows do not match episode metadata")

    @property
    def fps(self):
        return self.fps_value

    @property
    def num_frames(self):
        return self._num_frames

    @property
    def num_episodes(self):
        return len(self.episodes)

    @property
    def features(self):
        return self.meta.features

    @property
    def hf_features(self):
        feats = {}
        for key, ft in self.meta.features.items():
            if ft["dtype"] == "video":
                feats[key] = VideoFrame()
            elif tuple(ft["shape"]) == (1,):
                feats[key] = datasets.Value(dtype=ft["dtype"])
            else:
                feats[key] = datasets.Sequence(length=ft["shape"][0], feature=datasets.Value(dtype=ft["dtype"]))
        return datasets.Features(feats)

    def get_episode_data(self, episode_pos: int) -> dict:
        ep = self.episodes[episode_pos]
        rec = self.source_episodes[ep]
        sl = slice(rec["dataset_from_index"], rec["dataset_from_index"] + rec["length"])
        return {c: torch.from_numpy(np.ascontiguousarray(self.arrays[c][sl])) for c in _NON_VIDEO_COLUMNS}

    # ----------------------------------------------------------------- query
    def _get_query_indices(self, idx, ep_pos):
        ep_start, ep_end = int(self._local_from[ep_pos]), int(self._local_to[ep_pos])
        query_indices = {key: [max(ep_start, min(ep_end - 1, idx + d)) for d in delta]
                         for key, delta in self.delta_indices.items()}
        padding = {f"{key}_is_pad": torch.BoolTensor([(idx + d < ep_start) | (idx + d >= ep_end) for d in delta])
                   for key, delta in self.delta_indices.items()}
        if self.subtask_video_sampler is not None:
            query_indices, padding = self.subtask_video_sampler.query_images(
                query_indices, padding, episode=self.episodes[ep_pos], frame=idx - ep_start,
                episode_start=ep_start, episode_length=ep_end - ep_start)
        return query_indices, padding

    def _decode(self, ep, key, local_frames):
        rec = self.source_episodes[ep]["videos"][key]
        path = str(self.source_root / self.video_path_template.format(
            video_key=key, chunk_index=rec["chunk_index"], file_index=rec["file_index"]))
        # Clamp to the last decodable frame (a few cameras store length-1 frames).
        clamped = [min(int(f), rec["num_video_frames"] - 1) for f in local_frames]
        unique = sorted(set(clamped))
        # Packed-file pts are multiples of 1/fps; round to the 1e-4 s grid.
        targets = [round(rec["from_timestamp"] + f / self.fps_value, 4) for f in unique]
        frames = _decode_exact(path, targets, max(self.tolerance_s, 1e-3))
        by_frame = {f: frames[t] for f, t in zip(unique, targets)}
        return torch.stack([by_frame[f] for f in clamped])  # uint8 [T, C, H, W]

    def _slot_only(self, frames):
        """Keep only the frames the model actually consumes.

        With the 4+1 sorted sampler the 33 image queries expand 9 model slots and
        RobotVideoDataset keeps positions [0, 4, ..., 32] only (the sampler
        asserts ``expanded[::4] == slots``). The other 24 positions are dropped
        before the model sees them, so they reuse the preceding slot's frame
        instead of being decoded. Slot frames are bit-identical either way.
        """
        sampler = self.subtask_video_sampler
        if sampler is None or sampler.sampling_mode != "mixed_4_1_padded" or len(frames) != 33:
            return frames
        return [frames[(i // 4) * 4] for i in range(len(frames))]

    def __len__(self):
        return self._num_frames

    def __getitem__(self, idx):
        if not 0 <= idx < self._num_frames:
            raise IndexError(idx)
        ep_pos = int(np.searchsorted(self._local_to, idx, side="right"))
        ep = self.episodes[ep_pos]
        offset = int(self._src_from[ep_pos]) - int(self._local_from[ep_pos])
        src_idx = idx + offset
        item = {c: torch.as_tensor(self.arrays[c][src_idx]) for c in _NON_VIDEO_COLUMNS}

        query_indices = None
        if self.delta_indices is not None:
            query_indices, padding = self._get_query_indices(idx, ep_pos)
            item.update(padding)
            for key, q in query_indices.items():
                if key in self.video_keys:
                    continue
                item[key] = torch.from_numpy(self.arrays[key][np.asarray(q) + offset])

        if self.during_training:
            ep_start = int(self._local_from[ep_pos])
            for key in self.video_keys:
                frames = ([q - ep_start for q in query_indices[key]] if query_indices is not None
                          and key in query_indices else [idx - ep_start])
                item[key] = self._decode(ep, key, self._slot_only(frames))

        task_idx = int(item["task_index"].item())
        item["task"] = self.meta.tasks[task_idx]
        if self.subtask_video_sampler is not None:
            frame = int(item["frame_index"].item())
            item["current_subtask_description"] = self.subtask_video_sampler.current_description(ep, frame)
            item["completed_subtask_descriptions"] = self.subtask_video_sampler.completed_descriptions(ep, frame)
            item["video_source"] = self.subtask_video_sampler.last_video_source.clone()
            item["video_time"] = self.subtask_video_sampler.last_video_time.clone()
            if self.subtask_video_sampler.history_slots > 0 and self.during_training:
                # Stage-2 history context (row-26): [first frame, newest <=4 subgoal
                # end frames, blanks], decoded from the same videos as the observation.
                rel, valid, order = self.subtask_video_sampler.history_frame_indices(ep, frame)
                item["history_order"] = torch.tensor(order, dtype=torch.long)
                for key in self.video_keys:
                    item[f"history__{key}"] = self._decode(ep, key, rel)
                item["history_valid"] = torch.tensor(valid, dtype=torch.bool)
        return item

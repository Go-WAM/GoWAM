"""Read-only, deterministic image sampling within the current subtask.

Segments are half-open [start_frame, end_frame). Actions, states, prompts and
their masks are deliberately outside this sampler's scope.

The ``mixed_4_1_padded`` mode is a fixed-horizon sampling mode. It selects
four fixed-horizon targets at offsets +8, +16, +24 and +32, adds the current
subtask's final frame, sorts those targets chronologically, and repeats the
latest target three times. The repeated targets preserve the model's existing
current-plus-eight-future (nine-frame) interface while making the five real
future targets explicit.
"""
from __future__ import annotations

from bisect import bisect_right
import hashlib
import json
import math
from pathlib import Path


class SubtaskVideoSampler:
    def __init__(self, annotation_path, episodes, fps, image_keys, num_observations=33,
                 sampling_mode='subtask_9', fixed_offsets=(8, 16, 24, 32), history_slots=0,
                 history_text_window_path=None):
        self.path = Path(annotation_path)
        self.image_keys = tuple(image_keys)
        self.num_observations = int(num_observations)
        self.sampling_mode = str(sampling_mode)
        self.fixed_offsets = tuple(int(v) for v in fixed_offsets)
        # Stage-2 history context: number of subgoal slots after the episode's
        # first frame (1 + history_slots RGB frames in total). 0 disables it.
        self.history_slots = int(history_slots)
        if self.history_slots < 0 or (self.history_slots and self.history_slots % 4):
            raise ValueError(f'history_slots must be 0 or a positive multiple of 4, got {self.history_slots}')
        # RoboDojo: per (episode, segment) cap on the text-history length so the
        # prompt fits context_len (scripts/robodojo/build_history_text_window.py).
        self.history_text_window = None
        if history_text_window_path is not None:
            raw = json.loads(Path(history_text_window_path).read_text())
            self.history_text_window = {int(ep): tuple(int(n) for n in v) for ep, v in raw.items()}
        if self.sampling_mode not in {'subtask_9', 'mixed_4_1_padded'}:
            raise ValueError(
                f'Unknown subtask sampling mode {self.sampling_mode!r}; '
                "expected 'subtask_9' or 'mixed_4_1_padded'"
            )
        if self.sampling_mode == 'mixed_4_1_padded':
            if self.num_observations != 33:
                raise ValueError('mixed_4_1_padded requires the existing 33-observation interface')
            if self.fixed_offsets != (8, 16, 24, 32):
                raise ValueError(
                    'mixed_4_1_padded is defined with fixed offsets (8, 16, 24, 32); '
                    f'got {self.fixed_offsets}'
                )
        if self.num_observations < 2 or not self.image_keys:
            raise ValueError('Subtask sampling requires image keys and at least two observations')
        content = self.path.read_bytes()
        self.sha256 = hashlib.sha256(content).hexdigest()
        self.lengths = {int(k): int(v['length']) for k, v in episodes.items()}
        self.ends = {}
        self.descriptions = {}
        segment_count = 0
        for line_number, line in enumerate(content.decode('utf-8').splitlines(), 1):
            if not line.strip():
                continue
            record = json.loads(line)
            episode = record['episode_index']
            if type(episode) is not int or episode not in self.lengths or episode in self.ends:
                raise ValueError(f'Unknown/duplicate episode at annotation line {line_number}: {episode}')
            if record['length'] != self.lengths[episode] or record['length'] <= 0:
                raise ValueError(f'Annotation length mismatch for episode {episode}')
            if not math.isclose(float(record['source_fps']), float(fps), rel_tol=0, abs_tol=1e-6):
                raise ValueError(f'Annotation FPS mismatch for episode {episode}')
            previous = 0
            ends = []
            descriptions = []
            for segment in record['segments']:
                start, end = segment['start_frame'], segment['end_frame']
                if type(start) is not int or type(end) is not int:
                    raise ValueError(f'Noninteger boundaries in episode {episode}')
                if start != previous or not start < end <= self.lengths[episode]:
                    raise ValueError(f'Gap, overlap or invalid segment in episode {episode}: {segment}')
                for field, frame in [('start', start), ('end', end)]:
                    if not math.isfinite(float(segment[field])) or abs(float(segment[field])*float(fps)-frame) > 0.51:
                        raise ValueError(f'Time/frame mismatch in episode {episode}: {segment}')
                if not isinstance(segment.get('description'), str) or not segment['description'].strip():
                    raise ValueError(f'Empty subtask description in episode {episode}')
                previous = end
                ends.append(end)
                descriptions.append(segment['description'].strip())
            if not ends or previous != self.lengths[episode]:
                raise ValueError(f'Incomplete subtask coverage for episode {episode}')
            self.ends[episode] = tuple(ends)
            self.descriptions[episode] = tuple(descriptions)
            segment_count += len(ends)
        if self.ends.keys() != self.lengths.keys():
            raise ValueError(f'Missing annotated episodes: {sorted(self.lengths.keys()-self.ends.keys())[:20]}')
        self.segment_count = segment_count

    def segment_last_frame(self, episode, frame):
        if episode not in self.ends or not 0 <= frame < self.lengths[episode]:
            raise IndexError(f'Invalid subtask anchor episode={episode}, frame={frame}')
        # At a segment's exclusive end, the current frame belongs to the next segment.
        segment_index = bisect_right(self.ends[episode], frame)
        return self.ends[episode][segment_index] - 1

    def completed_descriptions(self, episode, frame):
        """Descriptions of the subtasks completed before ``frame`` (end_frame <= frame), in order.

        RoboDojo: with history slots enabled, only the newest ``history_slots``
        completed subtasks are listed -- the same subtasks as the image slots."""
        self.segment_last_frame(episode, frame)  # same validity and half-open interval
        return self.completed_for_segment(episode, bisect_right(self.ends[episode], frame))

    def completed_for_segment(self, episode, segment):
        """Completed descriptions shown by the text history while in ``segment``:
        the newest ``history_slots`` (all if 0), further capped by the text window."""
        done = list(self.descriptions[episode][:segment])
        n = len(done)
        if self.history_slots > 0:
            n = min(n, self.history_slots)
        if self.history_text_window is not None:
            n = min(n, self.history_text_window[episode][segment])
        return done[len(done) - n:]

    def current_description(self, episode, frame):
        self.segment_last_frame(episode, frame)  # same validity and half-open interval
        return self.descriptions[episode][bisect_right(self.ends[episode], frame)]

    def max_history_subgoals(self, episode):
        """Largest number of completed subgoals any frame of ``episode`` can see."""
        return len(self.ends[episode]) - 1

    # Order id of a blank (empty) memory slot; real frames use 0..history_slots.
    BLANK_ORDER_ID = 5

    def history_frame_indices(self, episode, frame):
        """Return the Stage-2 history slots for an anchor frame.

        The history is ``[episode first frame, g_1, ..., g_k, blank, ...]`` (for
        k > history_slots, the newest history_slots subgoals g_{k-3}..g_k) with
        ``1 + history_slots`` entries, where ``g_j = end_frame_j - 1`` is the
        final frame of the j-th *completed* subtask (j < current subtask), in
        temporal order. Every subgoal frame is strictly before the anchor, so
        no future information enters the context. Blank slots are returned as
        index 0 with ``valid=False``; callers must overwrite them.
        Returns ``(indices, valid, order)``; order ids follow the content
        (blank-mem): 0 = first frame, j = j-th slot subgoal (1..4, also for the
        newest-4 window), BLANK_ORDER_ID = blank slot, e.g. k=1 0|1555.
        """
        if self.history_slots <= 0:
            raise RuntimeError('history_frame_indices requires history_slots > 0')
        self.segment_last_frame(episode, frame)  # validity and half-open interval
        completed = self.ends[episode][:bisect_right(self.ends[episode], frame)]
        # RoboDojo: episodes have up to 15 subtasks; keep the newest
        # ``history_slots`` completed subgoals (oldest are dropped), in temporal order.
        completed = completed[-self.history_slots:]
        subgoals = [end - 1 for end in completed]
        if any(goal >= frame for goal in subgoals):
            raise AssertionError(f'history subgoal is not in the past: {subgoals} vs frame {frame}')
        blanks = self.history_slots - len(subgoals)
        indices = [0] + subgoals + [0] * blanks
        valid = [True] * (1 + len(subgoals)) + [False] * blanks
        order = [0] + list(range(1, len(subgoals) + 1)) + [self.BLANK_ORDER_ID] * blanks
        return indices, valid, order

    def video_target_indices(self, episode, frame):
        """Return the model-level target slots before 33-point expansion.

        The returned list includes the current frame. In ``mixed_4_1_padded``
        it has nine entries: the current frame, five real future targets, and
        three copies of the chronologically latest target. Fixed targets are
        intentionally allowed to cross subtask boundaries and episode ends;
        endpoint clipping and padding are applied by ``query_images``.
        """
        last = self.segment_last_frame(episode, frame)
        if self.sampling_mode == 'subtask_9':
            # The native mode has nine model slots, all sampled uniformly from
            # the current anchor to the current subtask endpoint. Returning
            # these slots separately is useful for audit without changing the
            # established 33-observation interface.
            distance = last - frame
            denominator = self.num_observations - 1
            expanded = [
                frame + (2 * i * distance + denominator) // (2 * denominator)
                for i in range(self.num_observations)
            ]
            return expanded[::4]

        fixed = [frame + offset for offset in self.fixed_offsets]
        # Stable sorting retains the fixed-before-endpoint order when a target
        # is duplicated. No deduplication is intentional: every model slot
        # retains its defined temporal meaning.
        real_targets = [frame] + sorted(fixed + [last])
        if len(real_targets) != 6:
            raise AssertionError(f'Expected current + five targets, got {real_targets}')
        return real_targets + [real_targets[-1]] * 3

    def observation_indices(self, episode, frame):
        if self.sampling_mode == 'subtask_9':
            last = self.segment_last_frame(episode, frame)
            distance = last - frame
            denominator = self.num_observations - 1
            # Integer-only nearest rounding; half ties go toward the later
            # frame. Selecting slots [0,4,...,32] gives exactly the direct
            # nine-point rule.
            return [frame + (2*i*distance + denominator)//(2*denominator)
                    for i in range(self.num_observations)]

        targets = self.video_target_indices(episode, frame)
        # LeRobot still queries 33 image observations. Expand each adjacent
        # pair so RobotVideoDataset's existing [0,4,...,32] selection returns
        # exactly the nine target slots above.
        expanded = []
        for left, right in zip(targets[:-1], targets[1:]):
            for slot in range(4):
                expanded.append(left + (2 * slot * (right - left) + 4) // 8)
        expanded.append(targets[-1])
        if len(expanded) != self.num_observations or expanded[::4] != targets:
            raise AssertionError('4+1 expansion did not preserve the nine target slots')
        return expanded

    def _model_slot_metadata(self, episode, frame):
        """Return source/time labels for the nine model video slots.

        Source False denotes fixed horizon and True denotes current-subtask
        targets.  Time is normalized to [0,1] only for subtask targets; fixed
        targets carry zero because the Stage-1 time condition is subtask-only.
        """
        last = self.segment_last_frame(episode, frame)
        if self.sampling_mode == 'mixed_4_4_repeat_end':
            targets = [frame] + [frame + off for off in self.fixed_offsets] + [last] * 4
            sources = [False] + [False] * 4 + [True] * 4
            times = [0.0] + [0.0] * 4 + [1.0] * 4
            return targets, sources, times
        if self.sampling_mode == 'mixed_4_1_padded':
            fixed = [frame + off for off in self.fixed_offsets]
            pairs = [(value, False, 0.0) for value in fixed] + [(last, True, 1.0)]
            pairs.sort(key=lambda item: item[0])
            targets = [frame] + [item[0] for item in pairs]
            sources = [False] + [item[1] for item in pairs]
            times = [0.0] + [item[2] for item in pairs]
            latest = targets[-1]
            targets += [latest] * 3
            sources += [sources[-1]] * 3
            times += [times[-1]] * 3
            return targets, sources, times
        if self.sampling_mode == 'mixed_4_4':
            fixed = [frame + off for off in self.fixed_offsets]
            subtask = [frame + (2 * i * (last - frame) + 4) // 8 for i in range(1, 5)]
            pairs = [(value, False, 0.0) for value in fixed] + [
                (value, True, i / 4.0) for i, value in enumerate(subtask, 1)
            ]
            pairs.sort(key=lambda item: item[0])
            return ([frame] + [item[0] for item in pairs],
                    [False] + [item[1] for item in pairs],
                    [0.0] + [item[2] for item in pairs])
        # Native subtask_9 is retained for older baselines; metadata is neutral.
        targets = self.observation_indices(episode, frame)[::4]
        return targets, [False] * len(targets), [0.0] * len(targets)

    @staticmethod
    def _expand_slot_metadata(sources, times):
        expanded_sources, expanded_times = [], []
        for source, value in zip(sources[:-1], times[:-1]):
            expanded_sources.extend([source] * 4)
            expanded_times.extend([value] * 4)
        expanded_sources.append(sources[-1])
        expanded_times.append(times[-1])
        return expanded_sources, expanded_times

    def query_images(self, query_indices, padding, *, episode, frame, episode_start, episode_length):
        if episode_length != self.lengths[episode]:
            raise ValueError(f'Loaded episode length does not match subtask annotation: {episode}')
        import torch
        indices = self.observation_indices(episode, frame)
        targets, target_sources, target_times = self._model_slot_metadata(episode, frame)
        expanded_sources, expanded_times = self._expand_slot_metadata(target_sources, target_times)
        if len(expanded_sources) != self.num_observations:
            raise AssertionError(f'video metadata length {len(expanded_sources)} != {self.num_observations}')
        self.last_video_source = torch.tensor(expanded_sources, dtype=torch.bool)
        self.last_video_time = torch.tensor(expanded_times, dtype=torch.float32)
        for key in self.image_keys:
            if key not in query_indices or len(query_indices[key]) != self.num_observations:
                raise ValueError(f'Unexpected image query shape/key: {key}')
            raw = list(indices)
            clipped = [min(i, episode_length - 1) for i in raw]
            query_indices[key] = [episode_start + i for i in clipped]
            # In-range repeats (including the three repeated fill slots) are
            # real model targets. Only fixed targets beyond the episode are
            # padding, preserving the old endpoint-clamp convention.
            padding[f'{key}_is_pad'] = torch.tensor(
                [i >= episode_length for i in raw], dtype=torch.bool
            )
        return query_indices, padding

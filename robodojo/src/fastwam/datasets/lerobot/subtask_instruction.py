"""Train-only current-stage language, with whole-condition dropout.

Keep the original full-task prompt byte-for-byte on the task-only branch.
This module is shared by runtime selection and offline cache enumeration.
"""
import hashlib
import json
import os
from pathlib import Path
import random

DEFAULT_PROMPT = "A video recorded from a robot's point of view executing the following instruction: {task}"
SUBTASK_SUFFIX = " Current subtask: {subtask}"
# Stage-2 text history: completed subtask descriptions, appended last.
HISTORY_SUFFIX = " Completed subtasks: {completed}"
HISTORY_NONE = "none"


def condition_prompt(task, subtask=None, completed=None):
    """``completed`` is None (history text dropped) or a list of the completed
    subtask descriptions in temporal order; an empty list renders as "none"."""
    prompt = DEFAULT_PROMPT.format(task=task)
    if subtask is not None:
        if not isinstance(subtask, str) or not subtask.strip():
            raise ValueError('Current subtask description must be nonempty')
        prompt += SUBTASK_SUFFIX.format(subtask=subtask.strip())
    if completed is not None:
        if any(not isinstance(d, str) or not d.strip() for d in completed):
            raise ValueError('Completed subtask descriptions must be nonempty')
        text = ", ".join(d.strip() for d in completed) if completed else HISTORY_NONE
        prompt += HISTORY_SUFFIX.format(completed=text)
    return prompt


class SubtaskConditionDropout:
    """Private RNG per process/worker/rank; never consume global RNG streams."""
    def __init__(self, probability=0.5, seed=42):
        self.probability = float(probability)
        if not 0 <= self.probability <= 1:
            raise ValueError('subtask dropout probability must be in [0,1]')
        self.seed = int(seed)
        self._identity = None
        self._rng = None

    def keep(self):
        if self.probability in (0, 1):
            return self.probability == 0
        import torch
        worker = torch.utils.data.get_worker_info()
        # PID detects fork without making the draw depend on the host/PID.
        identity = (os.getpid(), os.environ.get('RANK', '0'),
                    worker.id if worker else -1, worker.seed if worker else self.seed)
        if self._identity != identity:
            stable = f'{self.seed}:{identity[1]}:{identity[2]}:{identity[3]}'
            self._rng = random.Random(int.from_bytes(hashlib.sha256(stable.encode()).digest(), 'big'))
            self._identity = identity
        return self._rng.random() >= self.probability


def enumerate_condition_prompts(dataset_dirs, annotation_paths, history_text=False, exclude_episodes=(),
                                history_window=0, history_text_window_path=None):
    """Enumerate actual (episode full task, segment description) pairs.

    With ``history_text``, also every (subtask kept/dropped) x (completed-subtask
    text) prompt of the non-excluded episodes. The completed list comes from
    SubtaskVideoSampler.completed_for_segment, exactly as at training time."""
    if len(dataset_dirs) != len(annotation_paths):
        raise ValueError('One subtask annotation path per dataset is required')
    from .subtask_video_sampler import SubtaskVideoSampler
    full, combined, pairs = set(), set(), []
    for root, annotation in zip(dataset_dirs, annotation_paths):
        root = Path(root)
        episodes = {r['episode_index']: r for r in
                    map(json.loads, (root/'meta/episodes.jsonl').read_text().splitlines())}
        tasks = {r['task'] for r in map(json.loads, (root/'meta/tasks.jsonl').read_text().splitlines())}
        info = json.loads((root/'meta/info.json').read_text())
        image_keys = [k for k, ft in info['features'].items() if ft['dtype'] in ('image', 'video')]
        sampler = SubtaskVideoSampler(annotation, episodes, info['fps'], image_keys,
            history_slots=history_window, history_text_window_path=history_text_window_path)
        full.update(condition_prompt(task) for task in tasks)
        for episode, record in sorted(episodes.items()):
            if len(record['tasks']) != 1 or record['tasks'][0] not in tasks:
                raise ValueError(f'Expected one known full task per episode: {episode}')
            task = record['tasks'][0]
            descriptions = sampler.descriptions[episode]
            for segment, description in enumerate(descriptions):
                prompt = condition_prompt(task, description)
                combined.add(prompt)
                pairs.append(dict(episode_index=episode, segment_index=segment,
                    task=task, subtask=description, prompt=prompt))
                if history_text and episode not in exclude_episodes:
                    completed = sampler.completed_for_segment(episode, segment)
                    combined.add(condition_prompt(task, None, completed))
                    combined.add(condition_prompt(task, description, completed))
    return sorted(full | combined), dict(full_task_prompts=len(full),
        combined_prompts=len(combined), segment_pairs=len(pairs), pairs=pairs)

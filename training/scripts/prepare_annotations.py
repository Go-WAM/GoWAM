"""Convert LIBERO subtask time segments into frame-indexed annotations."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path


def convert_rows(episodes, fps, records):
    output, seen = [], set()
    for record in records:
        episode = record['episode_index']
        if type(episode) is not int or episode in seen or episode not in episodes:
            raise ValueError(f'Unknown or duplicate episode: {episode}')
        seen.add(episode)
        length = episodes[episode]
        if 'length' in record and record['length'] != length:
            raise ValueError(f'Annotation length differs for episode {episode}')
        if 'source_fps' in record and not math.isclose(float(record['source_fps']), float(fps), rel_tol=0, abs_tol=1e-6):
            raise ValueError(f'Annotation FPS differs for episode {episode}')
        previous, segments = 0, []
        for segment in record['segments']:
            start, end = float(segment['start']), float(segment['end'])
            if not math.isfinite(start) or not math.isfinite(end):
                raise ValueError(f'Invalid segment time in episode {episode}')
            first = segment.get('start_frame', round(start * fps))
            last = segment.get('end_frame', round(end * fps))
            if type(first) is not int or type(last) is not int:
                raise ValueError(f'Frame indices must be integers in episode {episode}')
            if first != previous or not first < last <= length:
                raise ValueError(f'Segments must cover episode {episode} continuously')
            if abs(start * fps - first) > 0.51 or abs(end * fps - last) > 0.51:
                raise ValueError(f'Time/frame mismatch in episode {episode}')
            description = segment['description']
            if not isinstance(description, str) or not description.strip():
                raise ValueError(f'Empty description in episode {episode}')
            segments.append(dict(start=start, end=end, description=description,
                                 start_frame=first, end_frame=last))
            previous = last
        if previous != length:
            raise ValueError(f'Segments must end at frame {length} in episode {episode}')
        output.append(dict(source_fps=float(fps), length=length, segments=segments,
                           episode_index=episode))
    if seen != set(episodes):
        raise ValueError('Provide one annotation record for every dataset episode')
    return sorted(output, key=lambda row: row['episode_index'])


def read_dataset(root):
    info = json.loads((root / 'meta/info.json').read_text())
    if info['codebase_version'] != 'v2.0' or info['fps'] != 10:
        raise ValueError('Expected physical-intelligence/libero LeRobot v2.0 at 10 FPS')
    expected = {'image': [256, 256, 3], 'wrist_image': [256, 256, 3], 'actions': [7], 'state': [8]}
    for key, shape in expected.items():
        if info['features'][key]['shape'] != shape:
            raise ValueError(f'Unexpected dataset feature: {key}')
    rows = [json.loads(line) for line in (root / 'meta/episodes.jsonl').read_text().splitlines() if line.strip()]
    episodes = {row['episode_index']: row['length'] for row in rows}
    if not rows or any(type(k) is not int or type(v) is not int or v <= 0 for k, v in episodes.items()):
        raise ValueError('Expected nonempty episodes with integer indices and positive lengths')
    if len(episodes) != len(rows) or len(rows) != info['total_episodes']:
        raise ValueError('Episode metadata count differs')
    if set(episodes) != set(range(info['total_episodes'])) or sum(episodes.values()) != info['total_frames']:
        raise ValueError('Episode indices or frame count differ')
    return episodes, info['fps']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, required=True)
    parser.add_argument('--segments', type=Path, required=True)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--check-only', action='store_true')
    args = parser.parse_args()
    if not args.check_only and args.output is None:
        parser.error('--output is required when writing annotations')
    dataset = args.dataset.expanduser().resolve()
    episodes, fps = read_dataset(dataset)
    segments = args.segments.expanduser().resolve()
    records = [json.loads(line) for line in segments.read_text().splitlines() if line.strip()]
    rows = convert_rows(episodes, fps, records)
    if not args.check_only:
        target = args.output.expanduser().resolve()
        if target == dataset or target.is_relative_to(dataset) or target == segments:
            raise ValueError('Choose a separate annotation output outside the source dataset')
        if target.exists():
            raise FileExistsError(target)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in rows))
    print(json.dumps({'episodes': len(rows), 'segments': sum(len(r['segments']) for r in rows),
                      'fps': fps, 'checked': True, 'written': not args.check_only}))


if __name__ == '__main__':
    main()

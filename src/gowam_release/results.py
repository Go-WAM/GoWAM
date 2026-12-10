"""Task-weighted LIBERO-Plus result aggregation."""
import csv
import json
from pathlib import Path

COUNTS = {'libero_spatial': 2402, 'libero_object': 2518, 'libero_goal': 2591, 'libero_10': 2519}


def collect(root, *, require_full=True):
    rows = {}
    for suite in COUNTS:
        for path in (Path(root) / suite).glob('*_results.json'):
            value = json.loads(path.read_text())
            key = suite, int(value['task_id'])
            if key in rows:
                raise ValueError(f'Duplicate task: {key}')
            if value.get('task_suite') != suite or value.get('total_episodes') != 1 or value.get('successes') not in (0, 1):
                raise ValueError(f'Wrong suite or one-trial protocol: {path}')
            if any(value.get(k) for k in ('error', 'exception', 'traceback')):
                raise ValueError(f'Infrastructure error in result: {path}')
            if ('success_episodes' in value and len(value['success_episodes']) != value['successes']) or (
                    'failure_episodes' in value and len(value['failure_episodes']) != 1 - value['successes']):
                raise ValueError(f'Episode accounting differs: {path}')
            if key[1] not in range(COUNTS[suite]):
                raise ValueError(f'Unknown task ID: {key}')
            rows[key] = int(value['successes'])
    expected = {(s, i) for s, n in COUNTS.items() for i in range(n)}
    if require_full and rows.keys() != expected:
        raise ValueError(f'Incomplete benchmark: {len(rows)}/10030 tasks')
    if not rows:
        raise ValueError('No task results found')
    total = sum(rows.values())
    return rows, {'complete': rows.keys() == expected, 'tasks': len(rows), 'successes': total,
                  'success_rate_pct': 100 * total / len(rows),
                  'by_suite': {s: {'tasks': sum(k[0] == s for k in rows),
                                  'successes': sum(v for k, v in rows.items() if k[0] == s)} for s in COUNTS}}


def summarize_results(output_dir, *, ckpt=None, config=None):
    rows, summary = collect(output_dir, require_full=False)
    summary.update(checkpoint=ckpt, config=config)
    (Path(output_dir) / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    return summary


def verify(root, reference_csv):
    rows, summary = collect(root)
    reference = {}
    with Path(reference_csv).open(newline='') as stream:
        for row in csv.DictReader(stream):
            key = row['suite'], int(row['task_id'])
            if key in reference or int(row['successes']) not in (0, 1):
                raise ValueError('Invalid reference CSV')
            reference[key] = int(row['successes'])
    if reference.keys() != rows.keys():
        raise ValueError('Reference task keys differ')
    summary.update(reference_successes=sum(reference.values()),
                   difference_pp=100 * (sum(rows.values()) - sum(reference.values())) / len(rows),
                   only_current=sum(rows[k] and not reference[k] for k in rows),
                   only_reference=sum(reference[k] and not rows[k] for k in rows))
    return summary

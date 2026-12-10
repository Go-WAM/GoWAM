#!/usr/bin/env python3
"""Summarize a full RoboDojo run with its native episode counts."""
import argparse
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def aggregate(rows, capabilities):
    by_task = {}
    for row in rows:
        task = row['task']
        base = task.removesuffix('_random')
        n, wins = int(row['episodes']), int(row['successes'])
        if n <= 0 or not 0 <= wins <= n:
            raise ValueError(f'Invalid episode counts: {task}')
        old_n, old_wins = by_task.get(base, (0, 0))
        by_task[base] = old_n + n, old_wins + wins
    values = {}
    for name, tasks in capabilities.items():
        values[name] = sum(100 * by_task[t][1] / by_task[t][0] for t in tasks) / len(tasks)
    return {'episodes': sum(n for n, _ in by_task.values()),
            'successes': sum(w for _, w in by_task.values()),
            'by_capability_success_rate_pct': values,
            'capability_mean_success_rate_pct': sum(values.values()) / len(values)}


def verify(summary_path):
    summary_path = Path(summary_path).resolve()
    summary = json.loads(summary_path.read_text())
    with (ROOT / 'reference_results/robodojo/tasks.csv').open() as f:
        reference = {r['task']: r for r in csv.DictReader(f)}
    manifest = json.loads((ROOT / 'manifests/robodojo.json').read_text())
    rows, seen = [], set()
    for result in summary['results']:
        task = result['task']
        if task in seen or task not in reference or result['status'] != 'PASS':
            raise ValueError(f'Duplicate, unknown or incomplete configuration: {task}')
        seen.add(task)
        path = Path(result['result_path'])
        if not path.is_absolute():
            path = summary_path.parent / path
        d = json.loads(path.read_text())
        n = int(d['eval_time'])
        if n != int(reference[task]['episodes']) or len(d['details']) != n:
            raise ValueError(f'Episode coverage differs: {task}')
        if any(type(e['success']) is not bool for e in d['details'].values()):
            raise ValueError(f'Invalid success labels: {task}')
        wins = sum(e['success'] for e in d['details'].values())
        if abs(wins / n - d['success_rate']) > 1e-7:
            raise ValueError(f'Inconsistent success rate: {task}')
        rows.append({'task': task, 'episodes': n, 'successes': wins})
    if seen != set(reference):
        raise ValueError('Expected all 54 RoboDojo configurations')
    result = aggregate(rows, manifest['capability_tasks'])
    ref = aggregate(list(reference.values()), manifest['capability_tasks'])
    result['difference_pp'] = result['capability_mean_success_rate_pct'] - ref['capability_mean_success_rate_pct']
    result['task_configs'] = len(rows)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--summary', type=Path, required=True)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    text = json.dumps(verify(args.summary), indent=2) + '\n'
    if args.output:
        args.output.write_text(text)
    print(text)

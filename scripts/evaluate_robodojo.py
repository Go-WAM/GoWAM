#!/usr/bin/env python3
"""Evaluate GoWAM with the RoboDojo benchmark runner."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def build_command(args):
    runner = str(args.robodojo_root / 'scripts/robodojo.sh')
    common = ['--policy-dir', 'XPolicyLab/policy/GoWAM', '--ckpt', args.model_dir.name,
              '--policy-env', args.policy_env, '--eval-env', args.eval_env,
              '--env-cfg', 'arx_x5', '--action-type', 'ee', '--seed', '0']
    if args.mode == 'smoke':
        return ['bash', runner, 'eval', *common, '--task', args.task,
                '--eval-num', '1', '--policy-gpu', str(args.gpu), '--env-gpu', str(args.gpu)]
    return ['bash', runner, 'benchmark', *common, '--eval-num', 'native',
            '--gpu-ids', args.gpu_ids, '--run-id', args.run_id, '--resume']


def validate_run_identity(args, identity):
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]{0,127}', args.run_id):
        raise ValueError('Use letters, digits, underscores, dots or hyphens in run-id')
    identity_path = args.robodojo_root / 'smoke_results' / (args.run_id + '_gowam_identity.json')
    summary_path = identity_path.with_name(args.run_id + '.json')
    if identity_path.exists():
        if json.loads(identity_path.read_text()) != identity:
            raise ValueError('This run-id belongs to a different evaluation; choose a new run-id')
    elif summary_path.exists():
        raise ValueError('Choose a new run-id for this GoWAM evaluation')


def check(args):
    manifest = json.loads((ROOT / 'manifests/robodojo.json').read_text())
    sys.path.insert(0, str(ROOT / 'src'))
    from gowam_release.validation import validate_training_assets, validate_wan_assets, source_identity
    kind = getattr(args, 'checkpoint_kind', 'released')
    checkpoint = getattr(args, 'checkpoint', None) or args.model_dir / 'model.pt'
    stats = getattr(args, 'stats', None) or args.model_dir / 'dataset_stats.json'
    if kind == 'trained':
        assets = validate_training_assets(checkpoint, stats, args.wan_root,
            schema_path=ROOT / 'manifests/robodojo_checkpoint_schema.json',
            stats_template=ROOT / 'model_assets/robodojo/dataset_stats.json')
    else:
        for name, spec in manifest['files'].items():
            path = args.model_dir / name
            if not path.is_file() or path.stat().st_size != spec['bytes'] or sha256(path) != spec['sha256']:
                raise ValueError(f'Model file checksum mismatch: {path}')
        assets = {'checkpoint_sha256': manifest['files']['model.pt']['sha256'],
                  'normalization_sha256': manifest['files']['dataset_stats.json']['sha256'],
                  'wan_assets': validate_wan_assets(args.wan_root)}
    for name in ('scripts/robodojo.sh', 'XPolicyLab/setup_policy_server.py', 'env_cfg/arx_x5.yml'):
        if not (args.robodojo_root / name).is_file():
            raise FileNotFoundError(args.robodojo_root / name)
    for name, expected in manifest['benchmark_source_sha256'].items():
        path = args.robodojo_root / name
        if not path.is_file() or sha256(path) != expected:
            raise ValueError(f'RoboDojo benchmark source differs: {name}')
    installed = args.robodojo_root / 'XPolicyLab/policy/GoWAM'
    source = ROOT / 'robodojo/policy/GoWAM'
    for path in source.iterdir():
        if path.is_file() and (not (installed / path.name).is_file() or sha256(installed / path.name) != sha256(path)):
            raise ValueError(f'Install the GoWAM adapter with robodojo/install_policy.py: {path.name}')
    identity = {'checkpoint_kind': kind, 'checkpoint': str(Path(checkpoint).resolve()),
                'stats': str(Path(stats).resolve()), 'assets': assets,
                'mode': args.mode, 'gpu_ids': args.gpu_ids if args.mode == 'full' else str(args.gpu),
                'policy_env': args.policy_env, 'eval_env': args.eval_env, 'sources': source_identity()}
    if args.mode == 'full':
        validate_run_identity(args, identity)
    return {'benchmark': 'RoboDojo', 'model': str(args.model_dir),
            'identity': identity, 'command': build_command(args)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--robodojo-root', type=Path, required=True)
    parser.add_argument('--model-dir', type=Path, required=True)
    parser.add_argument('--checkpoint-kind', choices=['released', 'trained'], default='released')
    parser.add_argument('--checkpoint', type=Path)
    parser.add_argument('--stats', type=Path)
    parser.add_argument('--wan-root', type=Path, required=True)
    parser.add_argument('--policy-env', required=True)
    parser.add_argument('--eval-env', required=True)
    parser.add_argument('--mode', choices=['smoke', 'full'], default='smoke')
    parser.add_argument('--task', default='stack_bowls')
    parser.add_argument('--gpu', type=int, default=0)
    parser.add_argument('--gpu-ids', default='0,1,2,3,4,5,6,7')
    parser.add_argument('--run-id', default='gowam_robodojo_seed0')
    parser.add_argument('--check-only', action='store_true')
    args = parser.parse_args()
    if args.checkpoint_kind == 'trained' and (args.checkpoint is None or args.stats is None):
        parser.error('--checkpoint and --stats are required for a trained checkpoint')
    if args.checkpoint_kind == 'released' and (args.checkpoint is not None or args.stats is not None):
        parser.error('Use --checkpoint-kind trained with --checkpoint and --stats')
    for name in ('robodojo_root', 'model_dir', 'wan_root'):
        setattr(args, name, getattr(args, name).expanduser().resolve())
    for name in ('checkpoint', 'stats'):
        if getattr(args, name) is not None:
            setattr(args, name, getattr(args, name).expanduser().resolve())
    report = check(args)
    print(json.dumps(report, indent=2), flush=True)
    if args.check_only:
        return
    if args.mode == 'full':
        record = args.robodojo_root / 'smoke_results' / (args.run_id + '_gowam_identity.json')
        record.parent.mkdir(parents=True, exist_ok=True)
        record.write_text(json.dumps(report['identity'], indent=2) + '\n')
    env = dict(os.environ, GOWAM_ROBODOJO_ROOT=str(ROOT / 'robodojo'),
               GOWAM_MODEL_DIR=str(args.model_dir),
               GOWAM_CHECKPOINT_PATH=report['identity']['checkpoint'],
               GOWAM_STATS_PATH=report['identity']['stats'],
               DIFFSYNTH_MODEL_BASE_PATH=str(args.wan_root), DIFFSYNTH_SKIP_DOWNLOAD='true')
    subprocess.run(report['command'], cwd=args.robodojo_root, env=env, check=True)


if __name__ == '__main__':
    main()

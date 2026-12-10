#!/usr/bin/env python3
"""Evaluate GoWAM on LIBERO-Plus."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from gowam_release.validation import MANIFEST, source_identity, validate_assets, validate_benchmark, validate_training_assets


def command(args, output):
    worker_count = 8 if args.mode == 'full' else 1
    return [sys.executable, 'experiments/libero/run_libero_manager.py', '--config-name', 'sim_libero.yaml',
            'task=libero_uncond_2cam224_1e-4', f'ckpt={args.checkpoint.resolve()}',
            f'EVALUATION.dataset_stats_path={args.stats.resolve()}', f'EVALUATION.output_dir={output}',
            'EVALUATION.num_trials=1', 'EVALUATION.sigma_shift=5.0', 'EVALUATION.compile_action_infer=false',
            'EVALUATION.num_steps_wait=30', 'EVALUATION.replan_steps=10', 'EVALUATION.binarize_gripper=true',
            'EVALUATION.visualize_future_video=false', 'EVALUATION.save_rollout_videos=false',
            f'output_dir={output / "unused_training_output"}',
            'MULTIRUN.task_suite_names=[libero_spatial,libero_object,libero_goal,libero_10]',
            f'MULTIRUN.num_gpus={worker_count}', f'MULTIRUN.task_file={output / "tasks.txt"}', 'seed=10000']


def resolved_config(args, output):
    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf
    from fastwam.utils.config_resolvers import register_default_resolvers
    register_default_resolvers()
    with initialize_config_dir(config_dir=str(ROOT / 'configs'), version_base='1.3'):
        cfg = compose(config_name='sim_libero', overrides=command(args, output)[4:])
    observed = (cfg.seed, cfg.model.proprio_dim, cfg.model.action_dit_config.action_dim,
                list(cfg.data.train.video_size), cfg.data.train.num_frames,
                cfg.data.train.action_video_freq_ratio, cfg.model.load_text_encoder,
                cfg.model.skip_dit_load_from_pretrain, cfg.model.action_dit_pretrained_path)
    if observed != (10000, 8, 7, [224, 448], 33, 4, True, True, None):
        raise ValueError(f'Model/observation protocol differs from F: {observed}')
    return OmegaConf.to_container(cfg, resolve=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--stats', type=Path)
    parser.add_argument('--checkpoint-kind', choices=['released', 'trained'], default='released')
    parser.add_argument('--wan-root', type=Path, required=True)
    parser.add_argument('--libero-root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--mode', choices=['full', 'smoke'], default='full')
    parser.add_argument('--suite', choices=['libero_spatial', 'libero_object', 'libero_goal', 'libero_10'], default='libero_spatial')
    parser.add_argument('--task-id', type=int, default=0)
    parser.add_argument('--check-only', action='store_true', help='Check model files and configuration on CPU')
    parser.add_argument('--resume', action='store_true', help='Continue evaluation using completed task results')
    args = parser.parse_args()
    if args.stats is None:
        if args.checkpoint_kind == 'trained':
            parser.error('--stats is required for a trained checkpoint')
        args.stats = ROOT / 'model_assets/libero_plus_best/dataset_stats.json'
    manifest = json.loads(MANIFEST.read_text())
    if args.task_id not in range(manifest['benchmark']['suite_tasks'][args.suite]):
        parser.error('Task ID outside the selected suite')
    output = args.output.expanduser().resolve()
    protected = [ROOT.resolve(), args.checkpoint.resolve().parent, args.wan_root.resolve(), args.libero_root.resolve()]
    if any(output == p or output in p.parents or output.is_relative_to(p) for p in protected):
        parser.error('Output must be a separate directory outside code, weights and benchmark assets')
    config = resolved_config(args, output)
    validate = validate_training_assets if args.checkpoint_kind == 'trained' else validate_assets
    assets = validate(args.checkpoint, args.stats, args.wan_root)
    benchmark = validate_benchmark(args.libero_root)
    identity = {'checkpoint_kind': args.checkpoint_kind, 'mode': args.mode, 'smoke_task': [args.suite, args.task_id] if args.mode == 'smoke' else None,
                'checkpoint': str(args.checkpoint.resolve()), 'stats': str(args.stats.resolve()),
                'wan_root': str(args.wan_root.resolve()), 'libero_root': str(args.libero_root.resolve()),
                'assets': assets, 'benchmark': benchmark, 'protocol': manifest['benchmark'],
                'sources': source_identity(), 'resolved_config': config}
    if output.exists():
        record = output / 'release_identity.json'
        if not args.resume or not record.is_file() or json.loads(record.read_text()) != identity:
            parser.error('Output exists; matching identity and explicit --resume required')
    if args.check_only:
        print(json.dumps({'status': 'cpu_preflight_passed', 'identity': identity,
                          'gpu_work': False, 'command': command(args, output)}, indent=2))
        return 0
    env = os.environ.copy()
    if env.get('PYTHONPATH'):
        print('Using isolated release PYTHONPATH for this invocation.')
    env['PYTHONPATH'] = os.pathsep.join([str(ROOT / 'src'), str(ROOT), str(args.libero_root.resolve())])
    env.update(GOWAM_LIBERO_ROOT=str(args.libero_root.resolve()),
               GOWAM_CHECKPOINT_KIND=args.checkpoint_kind,
               LIBERO_CONFIG_PATH=str(output / 'libero_config'),
               DIFFSYNTH_MODEL_BASE_PATH=str(args.wan_root.resolve()), DIFFSYNTH_SKIP_DOWNLOAD='true',
               HF_HUB_OFFLINE='1', HF_DATASETS_OFFLINE='1', MUJOCO_GL='egl', PYOPENGL_PLATFORM='egl',
               PYTHONHASHSEED='0', PYTHONDONTWRITEBYTECODE='1', OMP_NUM_THREADS='8',
               TOKENIZERS_PARALLELISM='false', PYTHONUNBUFFERED='1')
    # Check the visible GPU count before starting the evaluation workers.
    subprocess.run([sys.executable, '-c',
                    f'import torch; assert torch.cuda.device_count()>={8 if args.mode == "full" else 1}; '
                    'assert torch.cuda.is_bf16_supported()'], env=env, check=True)
    output.mkdir(parents=True, exist_ok=True)
    (output / 'release_identity.json').write_text(json.dumps(identity, indent=2) + '\n')
    (output / 'libero_config').mkdir(exist_ok=True)
    base = args.libero_root.resolve() / 'libero/libero'
    paths = {'benchmark_root': str(base), 'bddl_files': str(base / 'bddl_files'),
             'init_states': str(base / 'init_files'), 'assets': str(base / 'assets'),
             'datasets': str(output / 'unused_datasets')}
    import yaml
    (output / 'libero_config/config.yaml').write_text(yaml.safe_dump(paths))
    keys = [(s, i) for s, n in manifest['benchmark']['suite_tasks'].items() for i in range(n)]
    if args.mode == 'smoke':
        keys = [(args.suite, args.task_id)]
    (output / 'tasks.txt').write_text(''.join(f'{s},{i}\n' for s, i in keys))
    cmd = command(args, output)
    (output / 'launch.json').write_text(json.dumps({'command': cmd, 'resume_requested': args.resume,
        'rng_mode': manifest['benchmark']['rng_mode']}, indent=2) + '\n')
    subprocess.run(cmd, cwd=ROOT, env=env, check=True)
    if args.mode == 'full':
        subprocess.run([sys.executable, ROOT / 'scripts/verify_results.py', '--results', output,
                        '--output', output / 'comparison.json'], cwd=ROOT, env=env, check=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

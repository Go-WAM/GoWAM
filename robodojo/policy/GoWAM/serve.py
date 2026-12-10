"""Start the GoWAM policy with XPolicyLab's WebSocket server."""
import json
import os
from pathlib import Path
import subprocess
import sys

import yaml


def main():
    bench, task, checkpoint, env_cfg, action_type, seed, port, host = sys.argv[1:]
    policy_dir = Path(__file__).resolve().parent
    benchmark_root = policy_dir.parents[2]
    from XPolicyLab.utils.checkpoint_resolver import resolve_checkpoint_root
    from XPolicyLab.setup_policy_server import main as serve
    cfg = yaml.safe_load((policy_dir / 'deploy.yml').read_text())
    if os.environ.get('GOWAM_MODEL_DIR'):
        cfg['model_dir'] = os.environ['GOWAM_MODEL_DIR']
    cfg.update(bench_name=bench, task_name=task, ckpt_name=checkpoint,
               env_cfg_type=env_cfg, action_type=action_type, seed=int(seed),
               port=int(port), host=host)
    run_dir = resolve_checkpoint_root(cfg, policy_dir / 'checkpoints', policy_dir=policy_dir)
    if not run_dir.is_dir():
        raise ValueError('The checkpoint argument must point to the model directory')
    cfg.update(run_dir=str(run_dir), checkpoint_path=os.environ.get('GOWAM_CHECKPOINT_PATH', str(run_dir / 'model.pt')),
               dataset_stats_path=os.environ.get('GOWAM_STATS_PATH', str(run_dir / 'dataset_stats.json')))
    dim = subprocess.check_output(['bash', str(benchmark_root / 'XPolicyLab/utils/get_action_dim.sh'),
                                  str(benchmark_root), env_cfg], text=True).strip()
    cfg['action_dim'] = int(dim)
    if env_cfg != 'arx_x5' or action_type != 'ee':
        raise ValueError('GoWAM RoboDojo uses the arx_x5 EE16 action space')
    serve(cfg)


if __name__ == '__main__':
    main()

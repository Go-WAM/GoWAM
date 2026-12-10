"""Checkpoint, model asset and benchmark checks."""
from __future__ import annotations

import hashlib
import json
import math
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MANIFEST = ROOT / 'manifests/libero_plus_best.json'


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def validate_payload(payload, schema, *, expected_step=21350):
    expected = set(schema) | {'step', 'torch_dtype'}
    if not isinstance(payload, dict) or set(payload) != expected:
        raise ValueError('Checkpoint top-level components differ from the released F checkpoint')
    if type(payload['step']) is not int or payload['step'] < 0:
        raise ValueError('Checkpoint step must be a nonnegative integer')
    if expected_step is not None and payload['step'] != expected_step:
        raise ValueError('Checkpoint step differs from released F')
    if payload['torch_dtype'] != 'torch.bfloat16':
        raise ValueError('Checkpoint precision metadata differs from F')
    for component, shapes in schema.items():
        state = payload[component]
        if not isinstance(state, dict) or set(state) != set(shapes):
            raise ValueError(f'Checkpoint keys differ in {component}')
        for name, shape in shapes.items():
            if not hasattr(state[name], 'shape') or list(state[name].shape) != shape:
                raise ValueError(f'Checkpoint tensor shape differs: {component}.{name}')
    return True


def validate_checkpoint(path, *, schema_path=None, expected_step=21350):
    import torch
    schema_path = ROOT / 'manifests/checkpoint_schema.json' if schema_path is None else Path(schema_path)
    schema = json.loads(schema_path.read_text())
    payload = torch.load(path, map_location='cpu', mmap=True, weights_only=True)
    validate_payload(payload, schema, expected_step=expected_step)
    # Check the complete training checkpoint before inference loads its components.
    return {'step': payload['step'], 'training_only_components': ['history_branch', 'history_encoder']}


def validate_assets(checkpoint, stats, wan_root, *, verify_hashes=True):
    manifest = json.loads(MANIFEST.read_text())
    checkpoint, stats, wan_root = map(lambda p: Path(p).expanduser().resolve(), (checkpoint, stats, wan_root))
    for path in (checkpoint, stats):
        if not path.is_file():
            raise ValueError(f'Missing required file: {path}')
    if checkpoint.stat().st_size != manifest['checkpoint']['bytes']:
        raise ValueError('Checkpoint byte size differs from released F')
    if verify_hashes and sha256(checkpoint) != manifest['checkpoint']['sha256']:
        raise ValueError('Checkpoint SHA256 mismatch')
    if sha256(stats) != manifest['normalization']['sha256']:
        raise ValueError('Normalization SHA256 mismatch')
    wan_identity = validate_wan_assets(wan_root)
    return {'checkpoint_sha256': manifest['checkpoint']['sha256'],
            'normalization_sha256': manifest['normalization']['sha256'],
            'wan_assets': wan_identity, **validate_checkpoint(checkpoint)}


def validate_stats_shape(path, template_path):
    actual = json.loads(Path(path).read_text())
    template = json.loads(Path(template_path).read_text())

    def check_shape(value, expected):
        if isinstance(expected, dict):
            if not isinstance(value, dict) or set(value) != set(expected):
                raise ValueError('Normalization keys differ from the model processor')
            for key in expected:
                check_shape(value[key], expected[key])
        elif isinstance(expected, list):
            if not isinstance(value, list) or len(value) != len(expected):
                raise ValueError('Normalization dimensions differ from the model processor')
            for x, y in zip(value, expected):
                check_shape(x, y)
        elif type(value) not in (int, float) or not math.isfinite(value):
            raise ValueError('Normalization values must be finite numbers')

    if not isinstance(actual, dict) or not {'action', 'state'} <= actual.keys():
        raise ValueError('Normalization must contain action and state')
    for key in ('action', 'state'):
        check_shape(actual[key], template[key])
    return True


def validate_training_assets(checkpoint, stats, wan_root, *, schema_path=None, stats_template=None):
    checkpoint, stats, wan_root = map(lambda p: Path(p).expanduser().resolve(), (checkpoint, stats, wan_root))
    for path in (checkpoint, stats):
        if not path.is_file():
            raise ValueError(f'Missing required file: {path}')
    if stats_template is None:
        stats_template = ROOT / 'model_assets/libero_plus_best/dataset_stats.json'
    validate_stats_shape(stats, stats_template)
    info = validate_checkpoint(checkpoint, schema_path=schema_path, expected_step=None)
    return {'checkpoint_sha256': sha256(checkpoint), 'normalization_sha256': sha256(stats),
            'wan_assets': validate_wan_assets(wan_root), **info}


def validate_wan_assets(root):
    expected = json.loads((ROOT / 'manifests/wan_assets.json').read_text())
    for name, identity in expected.items():
        path = Path(root) / name
        if not path.is_file() or path.stat().st_size != identity['bytes'] or sha256(path) != identity['sha256']:
            raise ValueError(f'Wan asset missing or content differs: {name}')
    tokenizer = 'Wan-AI/Wan2.1-T2V-1.3B/google/umt5-xxl'
    if any(name.startswith(tokenizer + '/') for name in expected):
        folder = Path(root) / tokenizer
        actual = {str(path.relative_to(Path(root))) for path in folder.rglob('*')
                  if path.is_file() and not any(part.startswith('.') for part in path.relative_to(folder).parts)}
        wanted = {name for name in expected if name.startswith(tokenizer + '/')}
        if actual != wanted:
            raise ValueError('Tokenizer file set differs from the released asset manifest')
    return expected


def validate_benchmark(root):
    root = Path(root).expanduser().resolve()
    manifest = json.loads(MANIFEST.read_text())['benchmark']
    commit = None
    if (root / '.git').exists():
        try:
            commit = subprocess.check_output(['git', '-C', str(root), 'rev-parse', 'HEAD'],
                                             text=True, stderr=subprocess.DEVNULL).strip()
        except (OSError, subprocess.CalledProcessError) as exc:
            raise ValueError('Cannot verify LIBERO-Plus Git identity') from exc
    if commit is not None and commit != manifest['commit']:
        raise ValueError(f'LIBERO-Plus revision differs: {commit}')
    base = root / 'libero/libero'
    classification = json.loads((base / 'benchmark/task_classification.json').read_text())
    source_checksums = json.loads((ROOT / 'manifests/benchmark_sources.json').read_text())
    for name, expected in source_checksums.items():
        path = root / name
        if not path.is_file() or sha256(path) != expected:
            raise ValueError(f'LIBERO-Plus source identity differs: {name}')
    for suite, count in manifest['suite_tasks'].items():
        if len(classification[suite]) != count:
            raise ValueError(f'Unexpected task count in {suite}')
    for name in ('bddl_files', 'init_files', 'assets'):
        if not (base / name).is_dir():
            raise ValueError(f'Missing simulator resources: {name}')
    return {'benchmark_commit': commit,
            'declared_source_commit': manifest['commit'],
            'git_revision_verified': commit is not None,
            'classification_sha256': sha256(base / 'benchmark/task_classification.json'),
            'source_checksums_sha256': sha256(ROOT / 'manifests/benchmark_sources.json'),
            'asset_checks': {'source': 'sha256', 'classification': 'sha256', 'resources': 'presence'}}


def source_identity():
    result = {}
    for folder in ('src', 'configs', 'scripts', 'experiments', 'manifests', 'robodojo'):
        for path in sorted((ROOT / folder).rglob('*')):
            if path.is_file() and path.suffix in ('.py', '.json', '.yaml', '.yml', '.sh', '.toml'):
                result[str(path.relative_to(ROOT))] = sha256(path)
    return result

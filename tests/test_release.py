import csv
import ast
import logging
import os
import importlib.util
import json
import sys
import tempfile
import unittest
import hashlib
from unittest.mock import patch, Mock
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from gowam_release.results import collect, verify
from gowam_release.validation import validate_payload, validate_wan_assets, validate_training_assets, validate_assets, validate_stats_shape


class TensorShape:
    def __init__(self, *shape):
        self.shape = shape


class ReleaseTests(unittest.TestCase):
    def test_checkpoint_component_checks(self):
        schema = {'mot': {'w': [2]}, 'proprio_encoder': {'weight': [2, 3]}}
        payload = {'mot': {'w': TensorShape(2)}, 'proprio_encoder': {'weight': TensorShape(2, 3)},
                   'step': 21350, 'torch_dtype': 'torch.bfloat16'}
        self.assertTrue(validate_payload(payload, schema))
        for component in schema:
            bad = {k: v for k, v in payload.items() if k != component}
            with self.assertRaises(ValueError):
                validate_payload(bad, schema)
        bad = {**payload, 'proprio_encoder': {'weight': TensorShape(3, 2)}}
        with self.assertRaises(ValueError):
            validate_payload(bad, schema)
        with self.assertRaises(ValueError):
            validate_payload({**payload, 'extra': 1}, schema)

    def test_trained_checkpoint_keeps_shape_checks_and_allows_new_steps(self):
        schema = {'mot': {'w': [2]}}
        payload = {'mot': {'w': TensorShape(2)}, 'step': 5000, 'torch_dtype': 'torch.bfloat16'}
        with self.assertRaises(ValueError):
            validate_payload(payload, schema)
        self.assertTrue(validate_payload(payload, schema, expected_step=None))
        with self.assertRaises(ValueError):
            validate_payload({**payload, 'mot': {'w': TensorShape(3)}}, schema, expected_step=None)
        with self.assertRaises(ValueError):
            validate_payload({**payload, 'step': -1}, schema, expected_step=None)

    def test_trained_stats_and_identity_use_the_actual_files(self):
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            checkpoint, stats = folder / 'model.pt', folder / 'stats.json'
            checkpoint.write_bytes(b'new model weights')
            template = ROOT / 'model_assets/libero_plus_best/dataset_stats.json'
            values = json.loads(template.read_text())
            values['action']['default']['global_mean'][0] += 1
            stats.write_text(json.dumps(values))
            with patch('gowam_release.validation.validate_checkpoint', return_value={'step': 5000}), \
                 patch('gowam_release.validation.validate_wan_assets', return_value={'wan': 'same'}):
                result = validate_training_assets(checkpoint, stats, folder)
                self.assertEqual(result['checkpoint_sha256'], hashlib.sha256(checkpoint.read_bytes()).hexdigest())
                self.assertEqual(result['normalization_sha256'], hashlib.sha256(stats.read_bytes()).hexdigest())
                with self.assertRaises(ValueError):
                    validate_assets(checkpoint, stats, folder)
            values['state']['default']['global_min'].pop()
            stats.write_text(json.dumps(values))
            with self.assertRaises(ValueError):
                validate_stats_shape(stats, template)

    def test_trained_step_reaches_the_actual_worker_guard(self):
        import torch
        spec = importlib.util.spec_from_file_location('trained_worker_launch', ROOT / 'scripts/evaluate.py')
        launcher = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(launcher)
        schema = json.loads((ROOT / 'manifests/checkpoint_schema.json').read_text())
        payload = {c: {n: torch.empty(shape, dtype=torch.bfloat16, device='meta')
                       for n, shape in shapes.items()} for c, shapes in schema.items()}
        payload.update(step=10000, torch_dtype='torch.bfloat16')
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            weights = folder / 'weights'
            weights.mkdir()
            checkpoint = weights / 'step_010000.pt'
            torch.save(payload, checkpoint)
            stats = weights / 'dataset_stats.json'
            stats.write_bytes((ROOT / 'model_assets/libero_plus_best/dataset_stats.json').read_bytes())
            argv = ['evaluate.py', '--checkpoint-kind', 'trained', '--mode', 'smoke',
                    '--checkpoint', str(checkpoint), '--stats', str(stats),
                    '--wan-root', str(folder / 'wan'), '--libero-root', str(folder / 'libero'),
                    '--output', str(folder / 'output')]
            with patch.object(sys, 'argv', argv), \
                 patch('gowam_release.validation.validate_wan_assets', return_value={}), \
                 patch.object(launcher, 'validate_benchmark', return_value={}), \
                 patch.object(launcher.subprocess, 'run') as run:
                self.assertEqual(launcher.main(), 0)
            worker_env = run.call_args.kwargs['env']
            self.assertEqual(worker_env['GOWAM_CHECKPOINT_KIND'], 'trained')
            tree = ast.parse((ROOT / 'experiments/libero/eval_libero_single.py').read_text())
            function = next(n for n in tree.body if isinstance(n, ast.FunctionDef)
                            and n.name == '_load_model_checkpoint')
            namespace = {'torch': torch, 'os': os, 'logging': logging}
            exec(compile(ast.Module(body=[function], type_ignores=[]), 'worker_guard', 'exec'), namespace)
            model = Mock()
            with patch.dict(os.environ, worker_env, clear=True):
                namespace['_load_model_checkpoint'](model, str(checkpoint))
            model.load_checkpoint.assert_called_once_with(str(checkpoint))
            with patch.dict(os.environ, {'GOWAM_CHECKPOINT_KIND': 'released'}):
                with self.assertRaises(ValueError):
                    namespace['_load_model_checkpoint'](model, str(checkpoint))

    def make_result(self, root, suite='libero_spatial', task=0, **overrides):
        path = root / suite / f'gpu0_task{task}_results.json'
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({'task_suite': suite, 'task_id': task, 'total_episodes': 1,
                                   'successes': 1, **overrides}))
        return path

    def test_full_evaluation_requires_all_tasks(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.make_result(root)
            self.assertFalse(collect(root, require_full=False)[1]['complete'])
            with self.assertRaises(ValueError):
                collect(root)

    def test_errors_duplicates_and_wrong_protocol_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = self.make_result(root)
            duplicate = path.with_name('gpu1_task0_results.json')
            duplicate.write_text(path.read_text())
            with self.assertRaises(ValueError):
                collect(root, require_full=False)
            duplicate.unlink()
            for overrides in ({'total_episodes': 2}, {'error': 'worker crash'}, {'successes': 2},
                              {'task_suite': 'libero_goal'}, {'task_id': 99999}):
                self.make_result(root, **overrides)
                with self.assertRaises(ValueError):
                    collect(root, require_full=False)

    def test_reference_uses_weighted_total(self):
        reference = ROOT / 'reference_results/libero_plus_best/tasks.csv'
        with reference.open() as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(len(rows), 10030)
        self.assertEqual(len({(r['suite'], r['task_id']) for r in rows}), 10030)
        self.assertEqual(sum(int(r['successes']) for r in rows), 7896)
        summary = json.loads((reference.parent / 'summary.json').read_text())
        self.assertAlmostEqual(summary['overall']['success_rate_pct'], 100 * 7896 / 10030)

    def test_full_and_smoke_keep_the_declared_controls(self):
        spec = importlib.util.spec_from_file_location('release_evaluate', ROOT / 'scripts/evaluate.py')
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        args = SimpleNamespace(mode='full', checkpoint=Path('/tmp/model.pt'), stats=Path('/tmp/stats.json'))
        command = module.command(args, Path('/tmp/out'))
        for value in ('MULTIRUN.num_gpus=8', 'EVALUATION.num_trials=1', 'seed=10000',
                      'EVALUATION.num_steps_wait=30', 'EVALUATION.replan_steps=10',
                      'EVALUATION.sigma_shift=5.0', 'EVALUATION.compile_action_infer=false'):
            self.assertIn(value, command)
        args.mode = 'smoke'
        self.assertIn('MULTIRUN.num_gpus=1', module.command(args, Path('/tmp/out')))

    def test_readme_english_precedes_chinese(self):
        readme = (ROOT / 'README.md').read_text()
        self.assertLess(readme.index('## English'), readme.index('## 中文'))

    def test_resume_configuration_is_independent_of_launch_clock(self):
        spec = importlib.util.spec_from_file_location('release_eval_clock', ROOT / 'scripts/evaluate.py')
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        args = SimpleNamespace(mode='full', checkpoint=Path('/tmp/model.pt'), stats=Path('/tmp/stats.json'))
        with patch('hydra.core.utils.datetime') as clock:
            clock.now.return_value.strftime.return_value = 'clock-A'
            first = module.resolved_config(args, Path('/tmp/out'))
            clock.now.return_value.strftime.return_value = 'clock-B'
            second = module.resolved_config(args, Path('/tmp/out'))
        self.assertEqual(first, second)

    def test_wan_replacement_or_empty_tokenizer_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'manifests').mkdir()
            files = ('vae.pth', 'text.pth', 'tokenizer/tokenizer.json', 'tokenizer/spiece.model')
            expected = {}
            for name in files:
                path = root / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(b'original')
                expected[name] = {'bytes': 8, 'sha256': hashlib.sha256(b'original').hexdigest()}
            (root / 'manifests/wan_assets.json').write_text(json.dumps(expected))
            with patch('gowam_release.validation.ROOT', root):
                self.assertEqual(validate_wan_assets(root), expected)
                (root / 'vae.pth').write_bytes(b'replaced')
                with self.assertRaises(ValueError):
                    validate_wan_assets(root)
                (root / 'vae.pth').write_bytes(b'original')
                (root / 'tokenizer/spiece.model').unlink()
                with self.assertRaises(ValueError):
                    validate_wan_assets(root)


if __name__ == '__main__':
    unittest.main()

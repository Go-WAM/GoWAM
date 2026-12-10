import csv
import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]


def load(name, relative):
    spec = importlib.util.spec_from_file_location(name, ROOT / relative)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class RoboDojoReleaseTests(unittest.TestCase):
    def test_smoke_and_full_commands_use_the_protocol(self):
        module = load('robo_launcher', 'scripts/evaluate_robodojo.py')
        args = SimpleNamespace(robodojo_root=Path('/tmp/benchmark'), model_dir=Path('/tmp/model'),
                               policy_env='policy', eval_env='sim', mode='full',
                               gpu_ids='1,3', run_id='run', task='stack_bowls', gpu=2)
        full = module.build_command(args)
        self.assertEqual(full[full.index('--eval-num') + 1], 'native')
        self.assertEqual(full[full.index('--seed') + 1], '0')
        self.assertEqual(full[full.index('--ckpt') + 1], 'model')
        self.assertEqual(full[full.index('--gpu-ids') + 1], '1,3')
        args.mode = 'smoke'
        smoke = module.build_command(args)
        self.assertEqual(smoke[smoke.index('--eval-num') + 1], '1')
        self.assertEqual(smoke[smoke.index('--policy-gpu') + 1], '2')

    def test_policy_configuration_is_part_of_resume_identity(self):
        from gowam_release.validation import source_identity
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            config = folder / 'robodojo/policy/GoWAM/deploy.yml'
            config.parent.mkdir(parents=True)
            config.write_text('replan_steps: 24\n')
            with patch('gowam_release.validation.ROOT', folder):
                first = source_identity()
                config.write_text('replan_steps: 16\n')
                second = source_identity()
            self.assertNotEqual(first, second)
            self.assertIn('robodojo/policy/GoWAM/deploy.yml', first)

    def test_resume_identity_changes_with_checkpoint(self):
        module = load('robo_resume', 'scripts/evaluate_robodojo.py')
        with tempfile.TemporaryDirectory() as folder:
            args = SimpleNamespace(robodojo_root=Path(folder), run_id='model_seed0')
            identity = {'checkpoint_sha256': 'first'}
            module.validate_run_identity(args, identity)
            root = Path(folder) / 'smoke_results'
            root.mkdir()
            record = root / 'model_seed0_gowam_identity.json'
            record.write_text(json.dumps(identity))
            module.validate_run_identity(args, identity)
            with self.assertRaises(ValueError):
                module.validate_run_identity(args, {'checkpoint_sha256': 'second'})
            record.unlink()
            (root / 'model_seed0.json').write_text('{}')
            with self.assertRaises(ValueError):
                module.validate_run_identity(args, identity)

    def test_installer_preserves_existing_edits(self):
        module = load('robo_install', 'robodojo/install_policy.py')
        with tempfile.TemporaryDirectory() as folder:
            temp = Path(folder)
            release, benchmark = temp / 'release', temp / 'benchmark'
            support = release / 'benchmark_support'
            support.mkdir(parents=True)
            (release / 'policy/GoWAM').mkdir(parents=True)
            (release / 'policy/GoWAM/model.py').write_text('adapter')
            (benchmark / 'scripts').mkdir(parents=True)
            (benchmark / 'scripts/robodojo.sh').touch()
            (benchmark / 'XPolicyLab').mkdir()
            (benchmark / 'XPolicyLab/model_template.py').touch()
            (benchmark / 'support.txt').write_text('user edit')
            (support / 'support.txt').write_text('updated')
            h = lambda x: hashlib.sha256(x.encode()).hexdigest()
            (support / 'manifest.json').write_text(json.dumps({'support.txt': {
                'base_sha256': h('base'), 'installed_sha256': h('updated')}}))
            module.__file__ = str(release / 'install_policy.py')
            with self.assertRaises(ValueError):
                module.install(benchmark)
            self.assertEqual((benchmark / 'support.txt').read_text(), 'user edit')
            self.assertFalse((benchmark / 'XPolicyLab/policy/GoWAM').exists())
            (benchmark / 'support.txt').write_text('base')
            module.install(benchmark)
            self.assertEqual((benchmark / '.gowam_install_backup/support.txt').read_text(), 'base')
            self.assertEqual((benchmark / 'support.txt').read_text(), 'updated')
            with self.assertRaises(FileExistsError):
                module.install(benchmark)

    def test_robo_reference_uses_capability_means(self):
        module = load('robo_results', 'scripts/verify_robodojo_results.py')
        with (ROOT / 'reference_results/robodojo/tasks.csv').open() as f:
            rows = list(csv.DictReader(f))
        caps = json.loads((ROOT / 'manifests/robodojo.json').read_text())['capability_tasks']
        result = module.aggregate(rows, caps)
        self.assertEqual(result['episodes'], 2100)
        self.assertEqual(result['successes'], 152)
        self.assertAlmostEqual(result['capability_mean_success_rate_pct'], 7.25)
        self.assertNotAlmostEqual(100 * result['successes'] / result['episodes'], 7.25)

    def test_robo_result_coverage_and_counts(self):
        module = load('robo_result_validation', 'scripts/verify_robodojo_results.py')
        with (ROOT / 'reference_results/robodojo/tasks.csv').open() as f:
            reference = list(csv.DictReader(f))
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            results = []
            for r in reference:
                n, wins = int(r['episodes']), int(r['successes'])
                path = folder / (r['task'] + '.json')
                path.write_text(json.dumps({'eval_time': n, 'success_rate': wins / n,
                                           'details': {str(i): {'success': i < wins} for i in range(n)}}))
                results.append({'task': r['task'], 'status': 'PASS', 'result_path': path.name})
            summary = folder / 'summary.json'
            summary.write_text(json.dumps({'results': results}))
            self.assertEqual(module.verify(summary)['difference_pp'], 0)
            summary.write_text(json.dumps({'results': results[:-1]}))
            with self.assertRaises(ValueError):
                module.verify(summary)
            summary.write_text(json.dumps({'results': results + results[:1]}))
            with self.assertRaises(ValueError):
                module.verify(summary)

    def test_checkpoint_and_normalization_pairing(self):
        assets = json.loads((ROOT / 'manifests/model_downloads.json').read_text())
        for bench, folder in [('libero-plus', 'libero_plus_best'), ('robodojo', 'robodojo')]:
            p = ROOT / 'model_assets' / folder / 'dataset_stats.json'
            self.assertEqual(hashlib.sha256(p.read_bytes()).hexdigest(),
                             assets[bench]['files']['dataset_stats.json']['sha256'])
        self.assertNotEqual(assets['libero-plus']['files']['dataset_stats.json']['sha256'],
                            assets['robodojo']['files']['dataset_stats.json']['sha256'])


if __name__ == '__main__':
    unittest.main()

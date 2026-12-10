import importlib.util
import os
import subprocess
import sys
import json
import tempfile
from unittest.mock import patch
from pathlib import Path
import unittest

from omegaconf import OmegaConf

ROOT = Path(__file__).resolve().parents[1]


class TrainingPreparationTests(unittest.TestCase):
    def test_initialization_configs_match_training_models(self):
        for directory, action_dim in [('training', 7), ('robodojo', 16)]:
            with self.subTest(directory=directory):
                folder = ROOT / directory
                path = folder / 'scripts/preprocess_action_dit_backbone.py'
                spec = importlib.util.spec_from_file_location(directory + '_preprocess', path)
                module = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(module)
                video, action, config = module._load_model_config(folder / 'configs/model.yaml')
                self.assertEqual(action['action_dim'], action_dim)
                self.assertEqual(video['action_dim'], action_dim)
                self.assertEqual(action['hidden_dim'], 1024)
                self.assertEqual(OmegaConf.to_container(config, resolve=True),
                                 OmegaConf.to_container(OmegaConf.load(folder / 'configs/train.yaml').model,
                                                        resolve=True))
                self.assertTrue((folder / 'scripts/precompute_text_embeds.py').is_file())

    def test_robo_stats_entry_reaches_the_dataset_reader(self):
        path = ROOT / 'robodojo/scripts/robodojo/compute_stats.py'
        spec = importlib.util.spec_from_file_location('robo_stats_preparation', path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)

        class DatasetReaderReached(Exception):
            pass

        env = {key: '/tmp/gowam-preparation/' + key for key in (
            'GOWAM_TRAIN_DATA', 'GOWAM_ANNOTATIONS', 'GOWAM_STATS', 'GOWAM_HISTORY_TEXT',
            'GOWAM_TEXT_CACHE', 'GOWAM_TRAIN_OUTPUT')}
        with patch.dict(os.environ, env), patch.object(sys, 'argv', ['compute_stats.py', '--out', '/tmp/stats.json']), \
             patch.object(module, 'BaseLerobotDataset', side_effect=DatasetReaderReached) as dataset:
            with self.assertRaises(DatasetReaderReached):
                module.main()
            self.assertEqual(dataset.call_args.kwargs['dataset_dirs'], [env['GOWAM_TRAIN_DATA']])
            self.assertEqual(dataset.call_args.kwargs['action_size'], 32)

    def test_robo_history_window_help_runs_without_assets(self):
        script = ROOT / 'robodojo/scripts/robodojo/build_history_text_window.py'
        env = dict(os.environ, CUDA_VISIBLE_DEVICES='', PYTHONDONTWRITEBYTECODE='1',
                   PYTHONPATH=str(ROOT / 'robodojo/src'))
        result = subprocess.run([sys.executable, str(script), '--help'], env=env,
                                capture_output=True, text=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('tokenizer_dir', result.stdout)

    def test_libero_annotations_are_accepted_by_the_training_sampler(self):
        path = ROOT / 'training/scripts/prepare_annotations.py'
        spec = importlib.util.spec_from_file_location('libero_annotation_prepare', path)
        prepare = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(prepare)
        records = [{'episode_index': 0, 'segments': [
            {'start': 0.0, 'end': 4.0, 'description': 'pick up the object'},
            {'start': 4.0, 'end': 10.0, 'description': 'place the object'}]}]
        rows = prepare.convert_rows({0: 100}, 10, records)
        sampler_path = ROOT / 'training/src/fastwam/datasets/lerobot/subtask_video_sampler.py'
        spec = importlib.util.spec_from_file_location('training_annotation_consumer', sampler_path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'subtask_frame.jsonl'
            path.write_text(json.dumps(rows[0]) + '\n')
            sampler = module.SubtaskVideoSampler(path, {0: {'length': 100}}, 10,
                                                ['image', 'wrist_image'],
                                                sampling_mode='mixed_4_1_padded', history_slots=4)
            self.assertEqual(sampler.lengths[0], 100)
            self.assertEqual(rows[0]['segments'][0]['end_frame'], 40)
        with self.assertRaises(ValueError):
            prepare.convert_rows({0: 100, 1: 100}, 10, records)
        records[0]['segments'][1]['start'] = 4.2
        with self.assertRaises(ValueError):
            prepare.convert_rows({0: 100}, 10, records)


if __name__ == '__main__':
    unittest.main()

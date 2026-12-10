import contextlib
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
MODULE = importlib.util.spec_from_file_location('gowam_model_downloads', ROOT / 'scripts/download_models.py')
DOWNLOADS = importlib.util.module_from_spec(MODULE)
MODULE.loader.exec_module(DOWNLOADS)


class ModelDownloadTests(unittest.TestCase):
    def fixture(self, subfolder):
        contents = {'model.pt': b'model weights', 'dataset_stats.json': b'{"action": [0, 1]}'}
        spec = {'repo_id': 'WhitemainJoey/GoWAM', 'subfolder': subfolder,
                'files': {name: {'bytes': len(data), 'sha256': hashlib.sha256(data).hexdigest()}
                          for name, data in contents.items()}}
        return spec, contents

    def fake_hub(self, contents):
        def fetch(*, repo_id, filename, revision, local_dir):
            self.assertEqual(repo_id, 'WhitemainJoey/GoWAM')
            self.assertEqual(revision, 'test-revision')
            path = Path(local_dir) / filename
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(contents[Path(filename).name])
            return str(path)
        return fetch

    def test_both_subdirectories_download_to_the_existing_evaluation_layout(self):
        manifest = json.loads((ROOT / 'manifests/model_downloads.json').read_text())
        for benchmark, subfolder in [('libero-plus', 'libero_plus'), ('robodojo', 'robodojo')]:
            with self.subTest(benchmark=benchmark), tempfile.TemporaryDirectory() as folder:
                spec, contents = self.fixture(subfolder)
                self.assertEqual(manifest[benchmark]['repo_id'], spec['repo_id'])
                self.assertEqual(manifest[benchmark]['subfolder'], subfolder)
                output = Path(folder) / 'checkpoint'
                with patch('huggingface_hub.hf_hub_download', side_effect=self.fake_hub(contents)) as fetch, \
                     contextlib.redirect_stdout(io.StringIO()):
                    DOWNLOADS.download_files(spec, output, 'test-revision')
                self.assertEqual([call.kwargs['filename'] for call in fetch.call_args_list],
                                 [subfolder + '/' + name for name in contents])
                for name, data in contents.items():
                    self.assertEqual((output / name).read_bytes(), data)
                self.assertFalse((output / subfolder).exists())

    def test_completed_files_are_reused_and_missing_statistics_are_downloaded(self):
        spec, contents = self.fixture('libero_plus')
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder)
            (output / 'model.pt').write_bytes(contents['model.pt'])
            with patch('huggingface_hub.hf_hub_download', side_effect=self.fake_hub(contents)) as fetch, \
                 contextlib.redirect_stdout(io.StringIO()):
                DOWNLOADS.download_files(spec, output, 'test-revision')
                self.assertEqual(fetch.call_count, 1)
                self.assertEqual(fetch.call_args.kwargs['filename'], 'libero_plus/dataset_stats.json')
                fetch.reset_mock()
                DOWNLOADS.download_files(spec, output, 'test-revision')
                fetch.assert_not_called()

    def test_invalid_download_does_not_replace_an_existing_checkpoint(self):
        spec, contents = self.fixture('robodojo')
        corrupt = {**contents, 'model.pt': b'x' * len(contents['model.pt'])}
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder)
            previous = b'previous checkpoint'
            (output / 'model.pt').write_bytes(previous)
            with patch('huggingface_hub.hf_hub_download', side_effect=self.fake_hub(corrupt)):
                with self.assertRaisesRegex(ValueError, 'robodojo/model.pt'):
                    DOWNLOADS.download_files(spec, output, 'test-revision')
            self.assertEqual((output / 'model.pt').read_bytes(), previous)

    def test_corrupted_local_content_is_downloaded_again(self):
        spec, contents = self.fixture('robodojo')
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder)
            for name, data in contents.items():
                (output / name).write_bytes(data)
            (output / 'model.pt').write_bytes(b'x' * len(contents['model.pt']))
            with patch('huggingface_hub.hf_hub_download', side_effect=self.fake_hub(contents)) as fetch, \
                 contextlib.redirect_stdout(io.StringIO()):
                DOWNLOADS.download_files(spec, output, 'test-revision')
            self.assertEqual(fetch.call_count, 1)
            self.assertEqual((output / 'model.pt').read_bytes(), contents['model.pt'])


if __name__ == '__main__':
    unittest.main()

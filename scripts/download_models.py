#!/usr/bin/env python3
"""Download a GoWAM checkpoint and its normalization statistics."""
import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def matches(path, expected):
    if not path.is_file() or path.stat().st_size != expected['bytes']:
        return False
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest() == expected['sha256']


def download_files(spec, output, revision):
    from huggingface_hub import hf_hub_download

    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    for name, expected in spec['files'].items():
        destination = output / name
        if not matches(destination, expected):
            remote_name = f"{spec['subfolder']}/{name}"
            downloaded = Path(hf_hub_download(
                repo_id=spec['repo_id'], filename=remote_name, revision=revision,
                local_dir=output / '.downloads'))
            if not matches(downloaded, expected):
                raise ValueError(f'File checksum mismatch: {remote_name}')
            downloaded.replace(destination)
        print(destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--benchmark', choices=['libero-plus', 'robodojo'], required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--revision', default='main')
    args = parser.parse_args()
    spec = json.loads((ROOT / 'manifests/model_downloads.json').read_text())[args.benchmark]
    download_files(spec, args.output, args.revision)


if __name__ == '__main__':
    main()

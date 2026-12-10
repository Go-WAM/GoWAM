#!/usr/bin/env python3
"""Download a GoWAM checkpoint and its normalization statistics."""
import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--benchmark', choices=['libero-plus', 'robodojo'], required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--revision', default='main')
    args = parser.parse_args()
    from huggingface_hub import hf_hub_download
    spec = json.loads((ROOT / 'manifests/model_downloads.json').read_text())[args.benchmark]
    for name, expected in spec['files'].items():
        path = Path(hf_hub_download(repo_id=spec['repo_id'], filename=name,
                                   revision=args.revision, local_dir=args.output))
        h = hashlib.sha256()
        with path.open('rb') as f:
            for block in iter(lambda: f.read(4 * 1024 * 1024), b''):
                h.update(block)
        if path.stat().st_size != expected['bytes'] or h.hexdigest() != expected['sha256']:
            raise ValueError(f'File checksum mismatch: {name}')
        print(path)


if __name__ == '__main__':
    main()

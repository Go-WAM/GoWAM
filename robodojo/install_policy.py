"""Install the GoWAM adapter and XPolicyLab support files."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def install(root):
    root = Path(root).expanduser().resolve()
    release = Path(__file__).resolve().parent
    if not (root / 'scripts/robodojo.sh').is_file() or not (root / 'XPolicyLab/model_template.py').is_file():
        raise ValueError('Expected a RoboDojo checkout with XPolicyLab')
    target = root / 'XPolicyLab/policy/GoWAM'
    if target.exists() or target.is_symlink():
        raise FileExistsError(f'Policy directory already exists: {target}')
    support = release / 'benchmark_support'
    manifest = json.loads((support / 'manifest.json').read_text())
    updates = []
    for name, expected in manifest.items():
        source, destination = support / name, root / name
        if sha256(source) != expected['installed_sha256']:
            raise ValueError(f'Invalid support file: {name}')
        current = sha256(destination) if destination.is_file() else None
        if current == expected['installed_sha256']:
            continue
        if current != expected['base_sha256'] or destination.is_symlink():
            raise ValueError(f'Use the documented RoboDojo revision: {name}')
        backup = root / '.gowam_install_backup' / name
        if backup.exists():
            raise FileExistsError(backup)
        updates.append((source, destination, backup))
    for source, destination, backup in updates:
        if destination.is_file():
            backup.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(destination, backup)
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)
    shutil.copytree(release / 'policy/GoWAM', target)
    return target


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--robodojo-root', type=Path, required=True)
    print(install(parser.parse_args().robodojo_root))

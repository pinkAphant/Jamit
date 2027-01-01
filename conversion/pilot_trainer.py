"""Resolve the same image-capable trainer for local training and packing."""
import hashlib
from pathlib import Path
import subprocess

REVISION = 'e1c6a69c113d162041786692857642932be4918e'
DIGEST = 'ccc9cff19c9270038fde888ae60e11b701615e619961798aded97682faea6bfc'


def resolve_trainer(root: Path, repo: Path) -> Path:
    path = root / 'pr5-e1c6a69.py'
    if path.exists():
        content = path.read_bytes()
    else:
        content = subprocess.check_output([
            'git', '-C', str(repo), 'show', REVISION + ':packages/python/src/khr3/train.py'
        ])
        # The original pilot export has one extra trailing newline.
        content += b'\n'
    if hashlib.sha256(content).hexdigest() != DIGEST:
        raise ValueError(f'Unexpected trainer fingerprint for {path}')
    if not path.exists():
        with path.open('xb') as out:
            out.write(content)
    return path

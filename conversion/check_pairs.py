"""Audit the paired catalog without loading a model or executing targets."""
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path


def check_pairs(root: Path):
    expected = {}
    for line in (root / 'selected.jsonl').read_text(encoding='utf8').splitlines():
        asset = json.loads(line)
        key = asset['group']
        if key in expected:
            raise ValueError('duplicate selected group')
        expected[key] = ('valid' if asset['valid'] else 'train', Path(asset['glb']).stem)
    result = {}
    previous = {}
    for split in ('train', 'valid'):
        targets = {}
        views = defaultdict(set)
        keys = {name: set() for name in ('image', 'target', 'prompt')}
        image_targets = defaultdict(set)
        counts = Counter()
        with (root / (split + '.jsonl')).open(encoding='utf8') as rows:
            for number, line in enumerate(rows, 1):
                r = json.loads(line)
                group = r['group']
                where = f'{split} row {number}'
                if r['split'] != split or group not in expected or expected[group][0] != split:
                    raise ValueError(f'{where} has unexpected split or geometry')
                digest = sha256(r['target'].encode()).digest()
                if targets.setdefault(group, digest) != digest:
                    raise ValueError(f'{where} has inconsistent supervision')
                keys['target'].add(digest)
                photo = r['photo']
                if photo in views[group]:
                    raise ValueError(f'{where} repeats a view')
                views[group].add(photo)
                if photo is None and r['task'] == 'python':
                    keys['prompt'].add(r['prompt'])
                elif r['task'] == 'vision_python' and photo in {
                    f'views/{expected[group][1]}-{i}.jpg' for i in range(2)
                }:
                    image = sha256((root / photo).read_bytes()).digest()
                    keys['image'].add(image)
                    image_targets[image].add(digest)
                else:
                    raise ValueError(f'{where} has wrong task or photo')
                counts[r['task']] += 1
        groups = {g for g, (s, _) in expected.items() if s == split}
        if not groups or groups != set(views) or any(len(v) != 3 for v in views.values()):
            raise ValueError(f'{split} needs one text and two image rows per selected group')
        for name, values in keys.items():
            if previous.get(name, set()) & values:
                raise ValueError(f'cross-split duplicate {name}')
        previous = keys
        result[split] = dict(
            groups=len(groups), distinct_images=len(keys['image']),
            images_with_multiple_targets=sum(len(v) > 1 for v in image_targets.values()),
            **counts,
        )
    return result


if __name__ == '__main__':
    print(json.dumps(check_pairs(Path(__file__).resolve().parents[1] / 'exports/catalog/clean'), indent=2))

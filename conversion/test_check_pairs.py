import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from check_pairs import check_pairs
from pilot_trainer import resolve_trainer


class PairTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        (self.root / 'views').mkdir()
        selected = []
        for split in ('train', 'valid'):
            selected.append(dict(group=split, glb=split+'.glb', valid=split=='valid'))
            rows = [dict(group=split, split=split, target=split, prompt=split, task='python', photo=None)]
            for i in range(2):
                photo = f'views/{split}-{i}.jpg'
                (self.root / photo).write_bytes(photo.encode())
                rows.append(dict(rows[0], task='vision_python', photo=photo))
            self.write(split, rows)
        self.write('selected', selected)

    def write(self, name, rows):
        (self.root / (name+'.jsonl')).write_text('\n'.join(map(json.dumps, rows)))

    def test_complete(self):
        self.assertEqual(check_pairs(self.root)['valid']['distinct_images'], 2)

    def test_leaked_image(self):
        (self.root / 'views/valid-0.jpg').write_bytes(b'views/train-1.jpg')
        with self.assertRaisesRegex(ValueError, 'duplicate image'):
            check_pairs(self.root)

    def test_missing_and_mismatched(self):
        rows = list(map(json.loads, (self.root / 'valid.jsonl').read_text().splitlines()))
        self.write('valid', rows[:-1])
        with self.assertRaisesRegex(ValueError, 'two image'):
            check_pairs(self.root)
        rows[1]['target'] = 'wrong'
        self.write('valid', rows)
        with self.assertRaisesRegex(ValueError, 'inconsistent'):
            check_pairs(self.root)

    def test_changed_trainer(self):
        with patch('pilot_trainer.subprocess.check_output', return_value=b'bad'):
            with self.assertRaisesRegex(ValueError, 'fingerprint'):
                resolve_trainer(self.root, self.root)
        self.assertFalse((self.root / 'pr5-e1c6a69.py').exists())

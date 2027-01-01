import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from dense_c12 import check_revision, encode, split
from kaggle_dense import package
from score_c12 import compare, summary


class Paired(TestCase):
    def test_bad_dimension_and_pivot(self):
        ref = dict(geometry=True,size_mm=[1000,2200,50],joints={"door":{"pivot":[1,0,0]}})
        pred = dict(ref,size_mm=[1000,2200,40],joints={"door":{"pivot":[0,0,0]}})
        result = compare(ref,pred)
        self.assertEqual(result["delta_xyz_mm"],[0,0,-10])
        self.assertFalse(result["within_1mm"])
        self.assertEqual(result["correct"],0)
        self.assertFalse(result["joints_exact"])

    def test_missing_geometry(self):
        bad = dict(geometry=False,compiled=False,parsed=False,glb=False,joints={})
        scores = summary([dict(bad,**compare(dict(joints={"hinge":{}}),bad))],212)
        self.assertEqual(scores["pending"],211)
        self.assertIsNone(scores["axis_mae_mm"])
        self.assertEqual(scores["joint_recall"],0)
        self.assertEqual(scores["strict_pass"],0)

    def test_no_truncation(self):
        tok = SimpleNamespace(apply_chat_template=lambda m,**k: [0]*(1 if len(m)==2 else 16385))
        with self.assertRaises(ValueError):
            encode(tok,[1,2,3],True)
        self.assertEqual(encode(tok,[1,2,3],False),[0])

    def test_private(self):
        with self.assertRaises(RuntimeError):
            check_revision(SimpleNamespace(private=False))
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            package(folder)
            meta = json.loads((folder/"kernel-metadata.json").read_bytes())
            self.assertTrue(meta["is_private"] and meta["enable_gpu"])
            self.assertEqual(meta["machine_shape"],"NvidiaTeslaT4")
            path = folder/"valid.jsonl"
            path.write_text(json.dumps(dict(task="whole",messages=[])))
            with self.assertRaises(ValueError):
                split(path,"valid")

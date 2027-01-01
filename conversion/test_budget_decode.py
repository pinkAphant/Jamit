import json
import unittest
from budget_decode import boundary


class StructureTest(unittest.TestCase):
    prefix = '{"bodies":[{"solids":['
    solid = '{"kind":"box","name":"part","material":{"name":"a}"}}'

    def test_only_complete_solid(self):
        self.assertIsNone(boundary(self.prefix + self.solid[:-1], False))
        text = self.prefix + self.solid
        self.assertEqual(len(json.loads(text + boundary(text,False))['bodies']),1)

    def test_frame_then_leaf(self):
        frame = self.prefix + ','.join([self.solid]*3)
        self.assertIsNone(boundary(frame,True))
        frame += ',' + self.solid
        leaf = frame + boundary(frame,True) + ','.join([self.solid]*6)
        self.assertEqual(boundary(leaf,True),'],"joint":')
        self.assertIsNone(boundary(leaf + '],"joint":{"kind":"revolute"}',True))

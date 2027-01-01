import unittest
from itertools import product
from waterbear_c12 import summarize


class PairedEffects(unittest.TestCase):
    def test_contrasts(self):
        scores = {(g,m,t):g + 0.25*t - 0.125*(m>0)*t + 0.5*(m==2)
                  for g,m,t in product([1,4],range(3),[False,True])}
        summary = summarize(scores)
        self.assertEqual(summary['direct_typo']['mean'],0.25)
        self.assertEqual(summary['repair_noisy']['mean'],-0.125)
        self.assertEqual(summary['context_noisy']['mean'],0.5)
        self.assertEqual(summary['shield_noisy']['mean'],0.375)
        self.assertEqual(summary['repair_noisy']['lower'],2)
        del scores[4,1,False]
        with self.assertRaises(ValueError):
            summarize(scores)

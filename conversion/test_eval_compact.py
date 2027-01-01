"""Offline checks for the compact evaluation and JSON output parser."""
import unittest
from eval_compact import summarize
from generate_compact import compile_answer


class CompactEvaluation(unittest.TestCase):
    def test_one_vote_per_design(self):
        rows = [dict(group=g, task='part', parent=1., trained=x)
                for g, x in [('A', 0.5), ('A', 0.5), ('B', 1.5)]]
        summary = summarize(rows)
        self.assertEqual(summary['all']['trained'], 1.)
        self.assertEqual(summary['part']['improved'], 1)
        self.assertEqual(summary['part']['designs'], 2)

    def test_bad_json_rejected_before_compiling(self):
        for text in ('{}', '[]', '{"bodies":[],"bodies":[1]}', 'import os'):
            with self.subTest(text=text), self.assertRaises(ValueError):
                compile_answer(text, None)

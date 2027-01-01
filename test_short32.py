import json
import unittest

from local_model import c12_messages, editor_source


class Short32(unittest.TestCase):
    def test_prompt(self):
        brief = "c12 ct bay rowhouse door 1000x2200"
        messages = c12_messages(brief)
        self.assertEqual(messages[1]["content"], "Model " + brief + " as editable CAD. Return KHR3 CAD JSON at path [] using SI meters.")
        self.assertEqual(c12_messages(messages[1]["content"]), messages)

    def test_editor_literal(self):
        import ast
        doc = {"name":"door", "bodies":[{"id":"Base","enabled":True,"note":None}]}
        self.assertEqual(ast.literal_eval(editor_source(json.dumps(doc))[6:]),doc)

    def test_strict(self):
        for text in ('{"bodies":[1],"bodies":[2]}','{"bodies":[NaN]}','{"bodies":[', 'cad = {}'):
            with self.assertRaises(ValueError):
                editor_source(text)

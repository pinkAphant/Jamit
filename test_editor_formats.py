import unittest
from jamit_gradio import parse_cad

class EditorFormats(unittest.TestCase):
    def test_same_geometry(self):
        doc = parse_cad('cad = document("Cube", body("Base", box(1, 1, 1, at=[0, 0.5, 0])))')
        self.assertEqual(doc, parse_cad('cad = '+repr(doc)))
        wrapper = 'from khr3 import compile_glb\ndoc = '+repr(doc)+'\nglb = compile_glb(doc)'
        self.assertEqual(doc, parse_cad(wrapper))

    def test_no_unrestricted_python(self):
        for source in ('cad = open("x")', 'import os\ncad = {}',
                       'from khr3 import compile_glb\ndoc = {}\nglb = other(doc)'):
            with self.assertRaises(ValueError):
                parse_cad(source)

if __name__ == '__main__':
    unittest.main()

import unittest
from unittest.mock import Mock, patch
from khr3 import body, box, compile_glb, document, read_glb, solid, SOLID_KINDS
from cad_source import SOLID_FIELDS, SourceError
from cad_build import author, build_source
from app import build, GenerationError
from assembly import chunks, inspect
from desktop_scene import Scene
from fireworks_api import MAX_TOKENS, Problem, generate
from local_model import BASE_REVISION


class Generation(unittest.TestCase):
    def test_request(self):
        source = """cad = document("Chest", body("Case", box(1, 1, 1)),
    body("Lid", box(1, .1, 1, at=[0,.55,0]), motion="dynamic",
         joint={"parent":"Case","kind":"revolute","rangeDeg":[0,100]}))"""
        model = Mock(label='base', adapter=None)
        model.generate.return_value = dict(source=source, truncated=False, tokens=72)
        data = build('Toy chest', model)
        model.generate.assert_called_once_with('Toy chest')
        self.assertEqual(read_glb(data)['document']['bodies'][1]['joint']['rangeDeg'], [0, 100])
        meta = chunks(data)[0]['scenes'][0]['extras']['jamit']
        self.assertEqual(meta['source'], source)
        self.assertEqual(meta['settings']['revision'], BASE_REVISION)
        self.assertIsNone(meta['settings']['adapter'])
        scene = Scene(data)
        joint, = scene.joints.values()
        closed = joint.transform()
        joint.value = joint.opened
        self.assertFalse((joint.transform() == closed).all())

    def test_native(self):
        self.assertEqual(set(SOLID_KINDS),set(SOLID_FIELDS))
        data=build_source("""legs = []
for i in [0, 2]:
    legs.append(capsule(1.2,.32,.11,quat=[0,0,-sin(pi/12),cos(pi/12)],at=[i,1,0]))
cad=document("legs",body("legs",*legs))""")
        self.assertEqual(len(read_glb(data)['document']['bodies'][0]['solids']),2)

    def test_comprehension(self):
        data = build_source("""parts = [box(1, 1, 1, at=[i,0,0]) for i in range(3)]
cad = document("Row", body("Row", *parts))""")
        self.assertEqual(len(read_glb(data)['document']['bodies'][0]['solids']), 3)

    def test_native_radial_repeat(self):
        source = """cad = document("Feet", body("Base", solid("repeat", mode="radial",
    at=[0,.05,0], count=4, radius=.5, solid=box(.08,.1,.08))))"""
        data = build_source(source)
        self.assertEqual(inspect(data)['parts'], 4)

    def test_sampled_overlap_has_no_penetration_depth(self):
        for height in (2, 6):
            wall = box(1, height, 1)
            knob = solid('sphere', radius=.1, at=[.599, 0, 0])
            report = inspect(compile_glb(document('Overlap', body('Case', wall, knob))))
            self.assertEqual(len(report['findings']), 1)
            finding = report['findings'][0]
            self.assertEqual(finding['kind'], 'sampled_penetration')
            self.assertNotIn('depthM', finding)

    def test_worker(self):
        for code in ["open('/etc/hosts')", "import socket; socket.socket()", "import subprocess; subprocess.run(['/usr/bin/true'],check=True)"]:
            with self.assertRaises(SourceError):author(code+'; cad={}')

    def test_invalid(self):
        model = Mock(label='base', adapter=None)
        for text in ['import os', 'cad = {}', 'for i in range(300): pass', 'open("x")']:
            model.generate.return_value = dict(source=text, truncated=False, tokens=10)
            with self.assertRaises(GenerationError) as caught:
                build('test', model)
            self.assertEqual(caught.exception.source, text)
        model.generate.return_value = dict(source='cad = document(', truncated=True, tokens=1536)
        with self.assertRaisesRegex(GenerationError, 'Token limit'):
            build('test', model)

    @patch('fireworks_api.call')
    def test_fireworks_request_uses_16000_tokens(self, call):
        source = 'cad = document("Cube", body("Base", box(1, 1, 1)))'
        call.return_value = {'choices': [{'message': {'content': source}}]}
        data = generate('Cube', 'accounts/fireworks/models/glm-5p3-flash')
        request = call.call_args.args[1]
        self.assertEqual(request['max_tokens'], MAX_TOKENS)
        self.assertEqual(MAX_TOKENS, 16000)
        self.assertEqual(request['model'], 'accounts/fireworks/models/glm-5p3-flash')
        self.assertEqual(read_glb(data)['document']['name'], 'Cube')
        self.assertEqual(chunks(data)[0]['scenes'][0]['extras']['jamit']['settings']['max_tokens'], 16000)

    @patch.dict('os.environ', FIREWORKS_API_KEY='')
    def test_fireworks_missing_key(self):
        with self.assertRaisesRegex(Problem, 'FIREWORKS_API_KEY'):
            generate('Cube')

if __name__=='__main__':unittest.main()

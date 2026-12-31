import sys
import unittest
from unittest.mock import patch
from khr3 import body, box, compile_glb, document, read_glb, solid, SOLID_KINDS
from cad_source import SOLID_FIELDS, SourceError
from cad_build import author, build_source
from fireworks_api import SYSTEM, generate, Problem
from assembly import chunks, inspect

class Generation(unittest.TestCase):
    @patch('fireworks_api.call')
    def test_request(self, call):
        source = """cad = document("Chest", body("Case", box(1, 1, 1)),
    body("Lid", box(1, .1, 1, at=[0,.55,0]), motion="dynamic",
         joint={"parent":"Case","kind":"revolute","rangeDeg":[0,100]}))"""
        call.return_value = {'choices':[{'message':{'content':source}}]}
        for settings in [{},dict(max_tokens=18000,reasoning_effort='high')]:
            data = generate('Toy chest','custom-model', **settings)
            request = call.call_args.args[1]
            self.assertEqual(request['model'],'custom-model')
            self.assertEqual({k:v for k,v in request.items() if k not in ('model','messages')},settings)
            self.assertEqual(read_glb(data)['document']['bodies'][1]['joint']['rangeDeg'],[0,100])
            self.assertEqual(chunks(data)[0]['scenes'][0]['extras']['jamit']['source'],source)

    def test_prompt_example(self):
        _, marker, tail = SYSTEM.partition('Example:\n')
        self.assertTrue(marker, 'SYSTEM is missing its Python example')
        source, marker, _ = tail.partition('Native constructors:')
        self.assertTrue(marker, 'SYSTEM is missing the constructor heading')
        self.assertEqual(read_glb(build_source(source.strip()))['document']['name'], 'Small chest')

    @unittest.skipUnless(sys.platform == 'darwin', 'requires the macOS Python backend')
    def test_native(self):
        self.assertEqual(set(SOLID_KINDS),set(SOLID_FIELDS))
        data=build_source("""import khr3
def leg(i):
    return capsule(1.2,.32,.11,quat=[0,0,-sin(pi/12),cos(pi/12)],at=[i,1,0])
cad=document("legs",body("legs",*[leg(i) for i in range(3) if i!=1]))""")
        self.assertEqual(len(read_glb(data)['document']['bodies'][0]['solids']),2)

    def test_fallback(self):
        with patch('cad_build.sys.platform', 'linux'):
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

    @patch('fireworks_api.call')
    def test_invalid(self,call):
        for text in ['not JSON','cad = {}']:
            call.return_value={'choices':[{'message':{'content':text}}]}
            with self.assertRaises(Problem):generate('test','test')

if __name__=='__main__':unittest.main()

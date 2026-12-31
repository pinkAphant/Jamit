import unittest
from unittest.mock import patch
from khr3 import read_glb, SOLID_KINDS
from cad_source import SOLID_FIELDS, SourceError
from cad_build import author, build_source
from fireworks_api import SYSTEM, generate, Problem
from assembly import chunks

class Generation(unittest.TestCase):
    @patch('fireworks_api.call')
    def test_request(self, call):
        source = SYSTEM.split('Example:\n')[1].split('Native constructors:')[0].strip()
        call.return_value = {'choices':[{'message':{'content':source}}]}
        for settings in [{},dict(max_tokens=18000,reasoning_effort='high')]:
            data = generate('Toy chest','custom-model', **settings)
            request = call.call_args.args[1]
            self.assertEqual(request['model'],'custom-model')
            self.assertEqual({k:v for k,v in request.items() if k not in ('model','messages')},settings)
            self.assertEqual(read_glb(data)['document']['bodies'][1]['joint']['rangeDeg'],[0,100])
            self.assertEqual(chunks(data)[0]['scenes'][0]['extras']['jamit']['source'],source)

    def test_native(self):
        self.assertEqual(set(SOLID_KINDS),set(SOLID_FIELDS))
        data=build_source("""import khr3
def leg(i):
    return capsule(1.2,.32,.11,quat=[0,0,-sin(pi/12),cos(pi/12)],at=[i,1,0])
cad=document("legs",body("legs",*[leg(i) for i in range(3) if i!=1]))""")
        self.assertEqual(len(read_glb(data)['document']['bodies'][0]['solids']),2)

    def test_worker(self):
        for code in ["open('/etc/hosts')", "import socket; socket.socket()", "import subprocess; subprocess.run(['/usr/bin/true'],check=True)"]:
            with self.assertRaises(SourceError):author(code+'; cad={}')

    @patch('fireworks_api.call')
    def test_invalid(self,call):
        for text in ['not JSON','cad = {}']:
            call.return_value={'choices':[{'message':{'content':text}}]}
            with self.assertRaises(Problem):generate('test','test')

if __name__=='__main__':unittest.main()

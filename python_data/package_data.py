import ast,zipfile
from convert import *
stats={}
ids={}
for split in ['train','valid','sand3d','bridge']:
 ids[split]=set()
 n=0
 with open(split+'.python.jsonl','w',encoding='utf8') as f:
  for r in load(split+'.jsonl'):
   d=r['document']; binary=Path(r['glb']).read_bytes()
   assert hashlib.sha256(binary).hexdigest()==r['sha256']
   assert khr3.read_glb(binary)['document']==d
   code='from khr3 import compile_glb\n\ndoc = '+repr(d)+'\nglb = compile_glb(doc)\n'
   assert ast.literal_eval(ast.parse(code).body[1].value)==d
   prompt=r.get('prompt',r.get('brief','Treefort rope and plank suspension bridge, 3000 x 3000 x 1100 mm.')).split('Output format:')[0].strip()
   m=[dict(role='system',content='Write Python for khr3 0.43.0. Define an editable KhrCadDocument dictionary named doc using SI meters and assign compile_glb(doc) to glb. Return Python code only.'),dict(role='user',content=prompt),dict(role='assistant',content=code)]
   print(dump(dict(id=r['id'],messages=m)),file=f)
   ids[split].add(r.get('baseAssetId',r['id']));n+=1
 stats[split]=dict(verified=n,groups=len(ids[split]))
stats['shared_train_valid_groups']=len(ids['train']&ids['valid'])
stats['shared_sand3d_groups']=len(ids['sand3d']&(ids['train']|ids['valid']))
print(stats)
Path('checks.json').write_text(json.dumps(stats,indent=2))
with zipfile.ZipFile('khr3-python-datasets.zip','w',8) as z:
 for p in [*Path().glob('*.python.jsonl'),*Path().glob('*.errors.jsonl'),*Path().glob('*.py'),*Path().glob('*.mjs'),Path('README.md'),Path('report.json'),Path('checks.json'),Path('glb/bridge/00001.glb'),*Path('../khr3-wheels').glob('khr3-0.43.0*.whl')]:
  z.write(p,p.name if p.suffix=='.whl' else str(p))
with zipfile.ZipFile('khr3-python-datasets.zip') as z:assert z.testzip() is None

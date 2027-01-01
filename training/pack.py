import zipfile,ast
from train_kolmo import *
root=Path('.')
groups=[]
for split in ['train','valid']:
 rs=load(root,split);groups.append({r['group'] for r in rs})
 for r in rs:
  m=messages(root,r)
  if r['task']=='python':ast.parse(r['target'])
  else:json.loads(r['target'])
 print(split,len(rs),collections.Counter(r['task'] for r in rs))
assert not groups[0]&groups[1]
cells=[]
def cell(s,md=False):
 d=dict(cell_type='markdown' if md else 'code',source=s.splitlines(True),metadata={})
 if not md:d.update(outputs=[],execution_count=None)
 cells.append(d)
cell('# Kolmo authoring · Qwen3.5 2B\nAttach the extracted kolmo-kaggle dataset privately. Enable GPU and Internet for installation and the base model. Default 32 optimizer steps. The diagnostic loss uses one example per task. The adapter is saved under /kaggle/working/kolmo-adapter.',True)
cell('%pip install -q "transformers>=5.3,<6" peft accelerate')
cell("""import os,runpy
from pathlib import Path
scripts=list(Path('/kaggle/input').rglob('train_kolmo.py'))
assert len(scripts)==1, scripts
os.chdir('/kaggle/working')
os.environ['KOLMO_DATA']=str(scripts[0].parent)
os.environ['STEPS']='32'
runpy.run_path(str(scripts[0]),run_name='__main__')""")
Path('Kolmo.ipynb').write_text(json.dumps(dict(nbformat=4,nbformat_minor=4,metadata={'kernelspec':dict(name='python3',display_name='Python 3',language='python')},cells=cells)))
with zipfile.ZipFile('kolmo-kaggle.zip','w',8) as z:
 for p in [Path('train.jsonl'),Path('valid.jsonl'),Path('train_kolmo.py'),Path('catalog.json'),Path('Kolmo.ipynb'),*Path('views').glob('*.jpg')]:z.write(p)
with zipfile.ZipFile('kolmo-kaggle.zip') as z:assert z.testzip() is None;print(len(z.namelist()),Path(z.filename).stat().st_size)

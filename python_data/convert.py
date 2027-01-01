import khr3,json,hashlib,sys
from pathlib import Path
from collections import Counter
from contextlib import closing
def dump(x):return json.dumps(x,ensure_ascii=False,allow_nan=False,separators=(',',':'))
def load(f):
 with Path(f).open(encoding='utf8') as fin:
  for line in fin:yield json.loads(line)
def convert(split,rows):
 root=Path('glb',split);root.mkdir(exist_ok=True,parents=True)
 counts=Counter()
 with open(split+'.jsonl','w',encoding='utf8') as out,open(split+'.errors.jsonl','w',encoding='utf8') as bad:
  i=0
  while i<len(rows):
   with closing(khr3.compile_many(r['document'] for r in rows[i:])) as stream:
    while i<len(rows):
     r=rows[i];i+=1
     try:
      if 'error' in r:raise ValueError(r['error'])
      data=next(stream)
      doc=khr3.read_glb(data)['document']
      if doc!=r['document']:raise ValueError('embedded CAD differs')
     except (KeyError,AttributeError,TypeError,ValueError,RuntimeError,StopIteration) as e:
      print(dump(dict(index=i,id=r['id'],error=str(e)[:500])),file=bad,flush=True)
      counts['failed']+=1;break
     path=root/f'{i:05}.glb'
     path.write_bytes(data)
     print(dump(dict(**r,glb=path.as_posix(),sha256=hashlib.sha256(data).hexdigest())),file=out)
     counts['passed']+=1
     if i%500==0:print(split,i,counts,flush=True)
 print(split,len(rows),counts,flush=True)
 return dict(total=len(rows),**counts)
if __name__=='__main__':
 stats=json.loads(Path('report.json').read_text()) if Path('report.json').exists() else {'version':khr3.__version__}
 for s in sys.argv[1:] or ['train','valid','sand3d']:
  if s=='sand3d':
   rows=list(load('../../khr3-dataset/data_kolmo_v1/.cache/cubicwave_sand3d_lowered.jsonl'))
   for r in rows:r['document']=r.pop('doc')
  else:rows=list(load(s+'.input.jsonl'))
  stats[s]=convert(s,rows)
  Path('report.json').write_text(json.dumps(stats,indent=2))

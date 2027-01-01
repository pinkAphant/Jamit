import json,random,hashlib,collections
from pathlib import Path
from PIL import Image
import numpy as np
def load(file):return json.loads(Path(file).read_text(encoding='utf8'))
def write(file,rows):
 with Path(file).open('w',encoding='utf8') as f:
  for r in rows: print(json.dumps(r,ensure_ascii=False,separators=(',',':')),file=f)
cat=load('catalog.json')
assert not cat['errors']
rng=random.Random(97)
groups=collections.defaultdict(set)
for x in cat['results']:groups[x['domain']].add(x['recipe']['archetype'])
held=set()
for keys in groups.values():held.update(rng.sample(sorted(keys),max(1,round(len(keys)*.12))))
rows=[];pixels=[];labels=[]
def add(task,group,prompt,target,valid,photo=None):
 rows.append(dict(task=task,group=group,prompt=prompt,target=json.dumps(target,separators=(',',':')),split='valid' if valid else 'train',photo=photo))
for x in cat['results']:
 r=x['recipe'];key=r['archetype'];label=key.split('/')[-1].replace('_',' ').replace('-',' ')
 edit=''.join(f' Set {k} to {v}.' for k,v in r.get('parameters',{}).items())
 valid=key in held
 add('recipe',key,f'Create the {label} in {x["group"]}.'+edit,r,valid)
 if edit:add('edit',key,'Edit '+json.dumps(dict(archetype=key))+'.'+edit,r,valid)
 else:add('recipe',key,f'plese bbuild {label} from {x["group"]}',r,valid)
 add('physics',key,'Count mesh definitions and collider nodes in the stock exporter output for '+json.dumps(r),dict(meshes=x['meshes'],colliders=x['colliders']),valid)
 for i in (0,1):
  photo='views/'+Path(x['file']).stem+f'-{i}.jpg'
  add('vision',key,'Identify this catalog drawing. Return the default recipe.' if not edit else 'Identify this drawing and apply this edit.'+edit,r,valid,photo)
  if not edit:
   pixels.append(np.array(Image.open(photo).convert('RGB').resize((64,64))))
   labels.append([key,valid])
for r in load('authoring.json'):
 group=r['task']+'/'+r['group']
 add(r['task'],group,r['prompt'],r['target'],int(hashlib.sha256(group.encode()).hexdigest()[:6],16)%8==0)
for split in ['train','valid']:
 for line in Path('../khr3-conversion/'+split+'.python.jsonl').open(encoding='utf8'):
  r=json.loads(line);m=r['messages']
  rows.append(dict(task='python',group='py/'+r['id'],prompt=m[1]['content'],target=m[2]['content'],split=split,photo=None))
for split in ['train','valid']:
 a=[r for r in rows if r['split']==split];rng.shuffle(a);write(split+'.jsonl',a);print(split,collections.Counter(r['task'] for r in a))
assert not set(r['group'] for r in rows if r['split']=='valid') & set(r['group'] for r in rows if r['split']=='train')
np.save('pairs.npy',np.stack(pixels))
Path('pairs.json').write_text(json.dumps(labels))
print(len(held),'held-out catalog keys')
cache=Path('../caches/huggingface/hub')
for f in cache.glob('datasets--pifreak*/snapshots/**/*.jsonl'):
 records=[json.loads(l) for l in f.open(encoding='utf8')]
 seen=set();clean=[]
 for r in records:
  k=r['messages'][-1]['content'].strip()
  if not k or k in seen:continue
  seen.add(k);clean.append(r)
 write('aux-'+f.name,clean)
 print(f.name,len(records),len(clean))

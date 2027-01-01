"""Filter by visible geometry, exact source requirements and conservative training thresholds."""
from inventory import *
import numpy as np,gzip,struct
from PIL import Image
root=OUT/'clean'
root.mkdir(exist_ok=True)
wish={r['id']:r for r in lines(CW/'docs/metropolis-work-orders/mega_wishlist_queue.jsonl')}
metrics={r['glb']:r for r in lines(OUT/'audit.jsonl')}
idx=list(lines(OUT/'index.jsonl'))
assert set(metrics)=={r['glb'] for r in idx},'Run the complete audit first'
def read(r):
    with (OUT/'glb'/r['glb']).open('rb') as f:
        f.seek(12);n=struct.unpack('<I',f.read(4))[0];f.seek(20);return json.loads(f.read(n))
def review(r):
    a=metrics[r['glb']]
    if 'error' in a:return ['render']
    flags=[]
    if min(a['mm'])<.1:flags.append('thin')
    if abs(a['floor'])>1:flags.append('floor')
    if min(a['contrast0'],a['contrast1'])<5:flags.append('visibility')
    if a['degenerate']>.01*a['faces']:flags.append('degenerate')
    if r.get('approximations'):flags.append('approximate')
    if r['kind'] in ('native','prior'):flags.append('mesh_only')
    order=wish.get(r['id'])
    if order:
        if any(abs(x-y)>max(1,.01*y) for x,y in zip(a['mm'],order['dims_mm'])):flags.append('dimensions')
        if a['faces']>order['tri_budget']:flags.append('budget')
        if r['kind'] in ('native','prior'):
            g=read(r)
            names=[n['name'] for n in g['nodes'] if 'joint' in n.get('extensions',{}).get('KHR_physics_rigid_bodies',{}) and 'name' in n]
        else:
            g=read(r)
            bodies=g['scenes'][g.get('scene',0)]['extras']['khrCad']['document']['bodies']
            names=[b['id'] for b in bodies if b.get('joint')]
        if sorted(names)!=sorted(order['joints']):flags.append('joints')
    return flags
selected=[];seen=set();counts=collections.Counter();reviews=[]
for r in sorted(idx,key=lambda r:(r['id'] not in wish,r['id'])):
    flags=review(r)
    if not flags:
        group=metrics[r['glb']]['shape']
        if group in seen:flags.append('duplicate')
        else:
            seen.add(group)
            selected.append(dict(id=r['id'],glb=r['glb'],group=group,valid=int(group[:8],16)%10==0))
    counts.update(flags)
    reviews.append(dict(id=r['id'],glb=r['glb'],flags=flags))
save('review.jsonl',reviews)
save('clean/selected.jsonl',selected)
summary=dict(assets=len(idx),files=len(metrics),selected=len(selected),valid=sum(r['valid'] for r in selected),flags=counts)
print(summary,flush=True)
(root/'summary.json').write_text(json.dumps(summary,indent=2))
pairs=np.empty((len(selected)*2,64,64,3),dtype='uint8')
for i,r in enumerate(selected):
    for j in range(2):
        with Image.open(OUT/'audit'/(r['glb'][:-4]+f'-{j}.jpg')) as im:pairs[i*2+j]=im.resize((64,64),Image.Resampling.LANCZOS)
np.save(root/'pairs.npy',pairs)

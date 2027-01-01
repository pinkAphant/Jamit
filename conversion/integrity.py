from inventory import *
import gzip
index={r['id']:r for r in lines(OUT/'index.jsonl')}
count=size=0
with gzip.open(OUT/'editable.jsonl.gz','rt',encoding='utf8') as f:
    seen=set()
    for line in f:
        row=json.loads(line)
        k=row['asset'][:-4]
        assert k not in seen and row['sha']==index[k]['sha'] and row['document']['bodies']
        seen.add(k);size+=len(line.encode())
assert seen=={k for k,v in index.items() if v['kind'] in ('cad','rebuild')}
files={r['glb'] for p in ['index','existingcheck','meshes'] for r in lines(OUT/(p+'.jsonl'))}
for name in files:
    data=(OUT/'glb'/name).read_bytes()
    assert hashlib.sha256(data).hexdigest()+'.glb'==name
    count+=len(data)
result=dict(unique_glbs=len(files),glb_bytes=count,editable=len(seen),uncompressed=size,compressed=(OUT/'editable.jsonl.gz').stat().st_size)
(OUT/'integrity.json').write_text(json.dumps(result,indent=2))
print(result)

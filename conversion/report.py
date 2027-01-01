"""Join provenance to validated payloads. Keep ID coverage separate from source coverage."""
from inventory import *
import gzip,struct
def report():
    wish={r['id'] for r in lines(CW/'docs/metropolis-work-orders/mega_wishlist_queue.jsonl')}
    cad={r['sha']:r for p in sorted(OUT.glob('*checked.jsonl')) for r in lines(p) if r.get('glb')}
    meta={r['sha']:r for p in sorted((OUT/'native').glob('*.jsonl'),key=lambda p:p.stat().st_mtime) for r in lines(p)}
    meshes=list(lines(OUT/'meshes.jsonl'))
    native={r['key']:r for r in meshes if r['dir']=='native' and 'glb' in r}
    prior={r['key']:r for r in meshes if 'CubicWave' in r['dir'] and 'glb' in r}
    records={};failed=[];c12=set();aux=set();allids=set();variants=set()
    for s in lines(OUT/'sources.jsonl'):
        sha=s['sha']
        variants.add(sha)
        for ref in s['refs']:
            k=ref['id'];allids.add(k)
            if ref['origin'].startswith('aux-c12_stage2'):aux.add(k)
            if (k.startswith('c12_') or '_c12_' in k) or k in aux:c12.add(k)
            if sha in cad:records[k]=dict(cad[sha],id=k,kind='cad')
            elif sha in native:records.setdefault(k,dict(native[sha],id=k,sha=sha,kind='native'))
        if sha not in cad and sha not in native:failed.append(meta.get(sha,dict(id=s['id'],sha=sha,error='missing export')))
    for k in allids&prior.keys():records.setdefault(k,dict(prior[k],id=k,kind='prior'))
    for r in lines(OUT/'verified.jsonl'):
        assert r['triangles']<=r['budget']
        records.setdefault(r['id'],dict(r,kind='rebuild'))
    save('index.jsonl' ,(records[k] for k in sorted(records)))
    save('failed.jsonl',failed)
    save('unresolved.jsonl',(r for r in failed if r['id'] not in records))
    def counts(keys):return dict(total=len(keys),missing=len(keys-records.keys()),**collections.Counter(records[k]['kind'] for k in keys&records.keys()))
    existing=list(lines(OUT/'existingcheck.jsonl'))
    report=dict(wishlist=counts(wish),c12=counts(c12),c12_pair_ids=counts(aux),all=counts(allids),variants=len(variants),failed_variants=len(failed),existing=len(existing),existing_errors=sum('error'in r for r in existing),mesh_checks=len(meshes),mesh_errors=sum('error'in r for r in meshes),approximate=sum(bool(r['approximations']) for r in cad.values()),repairs=[r['id'] for r in existing if r['repairs']])
    print(json.dumps(report)[:1000])
    (OUT/'report.json').write_text(json.dumps(report,indent=2))
    if '--pack' in __import__('sys').argv:
        with gzip.open(OUT/'editable.jsonl.gz','wt',encoding='utf8',compresslevel=4) as f:
            for k,r in sorted(records.items()):
                if r['kind'] not in ('cad','rebuild'):continue
                with (OUT/'glb'/r['glb']).open('rb') as b:
                    b.seek(12);n=struct.unpack('<I',b.read(4))[0];b.seek(20);g=json.loads(b.read(n))
                doc=g['scenes'][g.get('scene',0)]['extras']['khrCad']['document']
                print(json.dumps(dict(asset=k+'.glb',document=doc,kind=r['kind'],sha=r['sha'],approximations=r['approximations'],repairs=r['repairs']),separators=(',',':')),file=f)
if __name__=='__main__':report()

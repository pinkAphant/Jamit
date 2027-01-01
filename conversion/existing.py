from inventory import *
ai=HOME.parent/'AI'
def docs():
    for split in ['train','valid','bridge']:
        for r in lines(ai/f'khr3-conversion/{split}.input.jsonl'):
            yield split,r['id'],r['document']
    for r in lines(HOME.parent/'khr3-dataset/data_kolmo_v1/.cache/cubicwave_sand3d_lowered.jsonl'):
        yield 'lowered',r['id'],r['doc']
    for f in sorted((ai/'kolmo_swarm/converted_cad_docs').glob('*.cad.json')):
        yield 'converted',f.name[:-9],json.loads(f.read_text(encoding='utf8'))
save('existing.jsonl',(dict(id=split+'/'+name,sha=hashlib.sha256(json.dumps(doc,sort_keys=True).encode()).hexdigest(),document=doc) for split,name,doc in docs()))

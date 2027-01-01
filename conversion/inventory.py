"""Inventory distinct local Sand3D programs, retaining aliases and provenance."""
from pathlib import Path
import hashlib,json,re,collections
HOME=Path(__file__).resolve().parents[1]
CW=HOME.parent/'CubicWave'
OUT=HOME/'exports/catalog'
OUT.mkdir(exist_ok=True,parents=True)
def lines(f):
    with f.open(encoding='utf-8-sig') as stream:
        for line in stream:
            if line.strip(): yield json.loads(line)
def save(name,items):
    with (OUT/name).open('w',encoding='utf8') as f:
        for r in items: print(json.dumps(r,ensure_ascii=False),file=f)
def build():
    rows={}
    def add(name,src,tag,path=''):
        src=src.strip().replace('\r\n','\n')
        if src.startswith('```'):
            src=src.partition('\n')[2].split('```')[0].strip()
        digest=hashlib.sha256(src.encode()).hexdigest()
        r=rows.setdefault(digest,dict(id=name,sha=digest,source=src,refs=[]))
        r['refs'].append(dict(id=name,origin=tag,path=path))
    for folder in ['renders/wishlist_retry/accepted','renders/wishlist_run/accepted','sand3d/programs','out_sand3d_hf','out_sand3d_mashup','delivery']:
        for f in sorted((CW/folder).rglob('*.py')):
            s=f.read_text(encoding='utf-8-sig',errors='replace')
            if 'sand3d' in s and ('def build(' in s or folder.startswith('renders/')):
                add(f.stem,s,folder,f.relative_to(CW).as_posix())
    for r in lines(CW/'renders/wishlist_run/results.jsonl'):
        if r.get('completion'):add(r['id'],r['completion'],'wishlist_raw')
    for f in [CW/'renders/v7_s2/stage2_train_v7_master_c12.jsonl',CW/'renders/v7_s2/stage1_train_v7_screened.jsonl',*sorted((HOME.parent/'AI/kolmo-lab').glob('aux-*.jsonl'))]:
        for i,r in enumerate(lines(f)):
            m=r['messages']
            if 'set_planner' in f.name:continue
            match=re.search(r'Piece ID: .([^\x60\n]+)',m[-2]['content'])
            add(match[1] if match else f.stem+'_'+str(i),m[-1]['content'],f.name,str(i))
    save('sources.jsonl',rows.values())
    wish={r['id'] for r in lines(CW/'docs/metropolis-work-orders/mega_wishlist_queue.jsonl')}
    known={ref['id'] for r in rows.values() for ref in r['refs']}
    print(len(rows),len(known),len(wish),len(wish-known))
    print(collections.Counter(r['refs'][0]['origin'] for r in rows.values()))
if __name__=='__main__':build()

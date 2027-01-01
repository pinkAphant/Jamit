"""Trace locally generated programs with the existing CubicWave converter. Use only trusted inputs."""
from inventory import *
import sys,ast,math,random
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0,str(CW/'tools/kolmo_khr3_swarm'))
sys.path.append(str(CW/'sand3d/programs'))
import sand3d_to_khr3 as tracing
import numpy as np

from screening import screen,missing
def lower(row):
    name=row['id']
    out=dict(id=name,sha=row['sha'])
    try:
        src=row['source']
        src=ast.unparse(screen(src))
        np.random.seed(0);random.seed(0)
        r=tracing.convert_sand3d_source(src,asset_name=name,domain='c12' if name.startswith('c12_') else 'auto')
        if not r['ok']:return dict(out,error=r['error'],status=r['status'])
        doc=r['document']
        json.dumps(doc,allow_nan=False)
        return dict(out,document=doc,approximations=r['approximated_ops'])
    except Exception as e:return dict(out,error=str(e)[:220],status=type(e).__name__)
if __name__=='__main__':
    with ProcessPoolExecutor(5) as pool:
        with (OUT/'pending.jsonl').open('w',encoding='utf8') as f:
            for i,r in enumerate(pool.map(lower,missing(),chunksize=12)):
                print(json.dumps(r,ensure_ascii=False,separators=(',',':')),file=f)
                if i%300==0:f.flush();print(i,flush=True)

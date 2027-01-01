"""Run with CubicWave's bpy Python, only on trusted programs."""
from screening import *
import sys,random,os
sys.path.extend([str(CW/'sand3d'),str(CW/'sand3d/programs'),str(CW/'tools')])
import sand3d as s3d
from export_khr import export_piece
import numpy as np
dest=OUT/'native'
dest.mkdir(exist_ok=True)
i,n=map(int,sys.argv[1:3])
with (dest/f'{i}-{os.getpid()}.jsonl').open('a',encoding='utf8') as f:
    for j,r in enumerate(missing()):
        if j%n!=i: continue
        sha=r['sha']
        path=dest/(sha+'.glb')
        if path.exists():continue
        if len(sys.argv)>3 and sys.argv[3] not in r['id']+r['source']:continue
        row=dict(id=r['id'],sha=sha)
        try:
            random.seed(0);np.random.seed(0)
            local=CW/'sand3d/programs'/(r['id']+'.py')
            trusted=(r['id'].startswith('c12_') and local.is_file() and local.read_text(encoding='utf-8-sig').strip()==r['source'])
            tree=ast.parse(r['source']) if trusted and ('importlib.util' in r['source'] or r['id']=='c12_urban_contract_scene') else screen(r['source'])
            s3d.empty_scene()
            ns={'__name__':'piece','__file__':str(local)}
            exec(compile(ast.fix_missing_locations(tree),'piece','exec'),ns)
            obj=ns['build']()
            s3d.at(obj,z=0)
            export_piece(obj,path,meta=ns.get('PIECE_META') or {})
        except Exception as e:
            import traceback;traceback.print_exc();row['error']=str(e)[:200]
        print(json.dumps(row),file=f,flush=True)

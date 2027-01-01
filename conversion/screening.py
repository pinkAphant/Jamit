from inventory import *
import ast
HELPERS={p.stem for pat in ('*_kit.py','*_common.py') for p in (CW/'sand3d/programs').glob(pat)}
HELPERS.update({"c12_rci_builder","c12_rci_scenes","curb_kit","c12_escalator_3x9","_vehicle_shell","c12_bridge_river_approach_6x6","c12_igloo_shell_9m","c12_stone_stair_3x6","dock_shore_root"})
HELPERS.update(p.stem for pat in ['dock_*.py','c12_*.py'] for p in (CW/'sand3d/programs').glob(pat))
def screen(src):
    src=src.replace("s3d.intersect(band, clip)", "s3d.intersect(band, clip)\n            if not len(band.data.polygons): continue")
    src=src.replace('s3d.join(body, corners)','s3d.join(body, *corners)')
    for group,part in [('population','root'),('stems','frond'),('stems','tip')]:
        src=src.replace(f"getattr({group}, '{part}' + str(i))",f"_tip({group}, '{part}', i)")
    src=src.replace("MACCARON_MATS","MACARON_MATS").replace('#C4CC4"','#C4CC44"')
    src=src.replace("s3d.cos(","math.cos(").replace("s3d.sin(","math.sin(")
    if "math." in src and "import math" not in src:src+="\nimport math"
    if "roadtrip_fuel_tanker_truck" in src and "GLASS =" not in src:src+="\nGLASS=('glass','#9cc0cc')"
    src=src.replace('wood="','kind="')

    # Guard against incidental side effects. This is not a sandbox.
    tree=ast.parse(src)
    tree.body=[n for n in tree.body if not (
        isinstance(n,ast.If) and '__name__' in ast.unparse(n.test)
        or isinstance(n,ast.ImportFrom) and n.module=='pathlib'
        or isinstance(n,ast.Import) and all(a.name=='sys' for a in n.names)
        or isinstance(n,ast.Expr) and ast.unparse(n).startswith('sys.path.insert(')
        or isinstance(n,ast.ImportFrom) and n.module=='sand3d' and all(a.asname=='_smat' for a in n.names)
        or isinstance(n,ast.If) and ast.unparse(n.test).startswith("not getattr(_smat.look, '_kind_patch'"))]
    modified=False
    for n in ast.walk(tree):
        if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute):
            keys={k.arg for k in n.keywords}
            if n.func.attr=='cylinder' and 'd2' in keys:n.func.attr='cone'
            if n.func.attr=='material' and len(n.args)==1 and 'color' in keys and 'kind' not in keys:
                n.args.append(ast.Constant('glass' if 'opacity' in keys else 'oak'))
        if isinstance(n,ast.While):
            n.body[0:0]=ast.parse('_loop_count_guard()').body
            modified=True
        if isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id=='__import__' and len(n.args)==1 and isinstance(n.args[0],ast.Constant) and n.args[0].value in ('math','hashlib'):
            n.func.id='_safe_import'
            modified=True
        if isinstance(n,ast.Import): mods=[a.name for a in n.names]
        elif isinstance(n,ast.ImportFrom):mods=[n.module]
        else:mods=[]
        if any(m not in {'math','mathutils','json','hashlib','c12_rambler_common','random','sand3d','numpy','itertools','functools','collections','typing','__future__','dataclasses','colorsys','statistics'} and m not in HELPERS for m in mods):
            raise ValueError('external imports '+str(mods))
        if isinstance(n,ast.Name) and n.id in {'open','exec','eval','compile','getattr','setattr','globals','locals','vars','__import__','input','breakpoint'}:raise ValueError('dynamic call '+n.id)
        if isinstance(n,ast.Attribute) and (n.attr.startswith('__') or n.attr in {'load','save','savez','fromfile','tofile','memmap','ctypeslib','system','popen','loadtxt','savetxt','dump','dumps','DataSource'}): raise ValueError('external API '+n.attr)
    if modified:
        pre=ast.parse('''_budget=50000
def _loop_count_guard():
    global _budget
    _budget-=1
    if _budget<0:raise ValueError("loop limit")
def _safe_import(module):
    if module not in ("math","hashlib"):raise ValueError(module)
    return __import__(module)
''')
        tree.body.extend(pre.body)
    if '_tip(' in src:
        tree.body.extend(ast.parse('''def _tip(group,part,i):
    if part not in ('root','frond','tip') or type(i)!=int:raise ValueError(part)
    return getattr(group,part+str(i))
''').body)
    return tree

def missing():
    known=set()
    for path in OUT.glob('*checked.jsonl'):
        known.update(r['sha'] for r in lines(path) if r.get('glb'))
    for r in lines(OUT/'sources.jsonl'):
        if r['sha'] not in known:yield r

from pathlib import Path
import json,sys
sys.path.insert(0,str(Path('../kolmo_swarm').resolve()))
from sand3d_to_khr3 import convert_sand3d_source
p=Path('../../CubicWave/sand3d/programs/bridge_rope_plank_3x3.py').resolve()
r=convert_sand3d_source(p.read_text(encoding='utf8'),asset_name=p.stem,source_path=str(p),domain='prop')
assert r['ok'],r
Path('bridge.input.jsonl').write_text(json.dumps(r)+'\n')
print(r['id'],r['approximated_ops'],len(r['document']['bodies'][0]['solids']))

import json,hashlib
from PIL import Image
from pathlib import Path
root=Path('../../Kolmo/site/public/drawings')
atlas=Image.new("RGB",(2560,2400))
entries=[]
for r in json.load(open('catalog.json'))['results']:
 if 'parameters' in r['recipe']:continue
 key=r['recipe']['archetype']
 name=hashlib.sha256(key.encode()).hexdigest()[:12]
 i=len(entries)
 with Image.open('views/'+Path(r['file']).stem+'-0.jpg') as im:atlas.paste(im.resize((160,160)),(i%16*160,i//16*160))
 entries.append(dict(key=key,domain=r['domain'],name=name,colliders=r['colliders'],meshes=r['meshes']))
assert len(entries)==235
Path('../../Kolmo/site/src/drawingIndex.json').write_text(json.dumps(entries,indent=2)+'\n')

atlas.save(root.with_suffix('.webp'),quality=84)

from pathlib import Path
from jamit_exports import new_export, EXPORTS
from functools import lru_cache
import json
from PIL import Image,ImageOps
import numpy as np
LAB=Path(__file__).resolve().parents[1]/'AI/kolmo-lab'
def encoder(weights):
    import torch
    from torch import nn
    layers=[]
    for a,b in [(3,32),(32,64),(64,96),(96,128)]:
        layers.extend([nn.Conv2d(a,b,3,padding=1,bias=False),nn.BatchNorm2d(b),nn.GELU(),nn.MaxPool2d(2)])
    net=nn.Sequential(*layers,nn.AdaptiveAvgPool2d(2),nn.Flatten(),nn.Linear(512,128))
    net.load_state_dict(torch.load(weights,map_location='cpu',weights_only=True))
    net.eval()
    def encode(array):
        with torch.inference_mode():
            x=torch.tensor(array).permute(0,3,1,2).float()/255
            return nn.functional.normalize(net(x-torch.tensor([.925,.941,.953])[None,:,None,None]),dim=1)
    return encode

@lru_cache
def visual_index():
    encode=encoder(LAB/'kolmo-views.pt')
    keys=[k for k,_ in json.loads((LAB/'pairs.json').read_text())[::2]]
    catalog={r['recipe']['archetype']:r for r in json.loads((LAB/'catalog.json').read_text())['results'] if 'parameters' not in r['recipe']}
    features=encode(np.load(LAB/'pairs.npy')[::2])
    return keys,catalog,features,encode

CLEAN=Path(__file__).resolve().parent/'exports/catalog/clean'

@lru_cache
def cad_index():
    import torch
    encode=encoder(CLEAN/'retrieval.pt')
    rows=[json.loads(line) for line in (CLEAN/'selected.jsonl').read_text().splitlines()]
    gallery=np.load(CLEAN/'pairs.npy',mmap_mode='r')[::2]
    if len(rows)!=len(gallery):raise ValueError('Mismatched gallery and model inputs')
    features=torch.cat([encode(gallery[i:i+128]) for i in range(0,len(rows),128)])
    return rows,features,encode

def cad_match(photo,variant):
    rows,index,encode=cad_index()
    with Image.open(photo) as im:
        frame=ImageOps.pad(ImageOps.exif_transpose(im).convert('RGB'),(64,64),method=Image.Resampling.LANCZOS,color='#ecf0f3')
    nearest=(index@encode(np.asarray(frame)[None]).T).flatten().topk(5).indices.tolist()
    return rows[nearest[int(variant)-1]]

def matches(photo):
    keys,catalog,index,encode=visual_index()
    with Image.open(photo) as im:
        frame=ImageOps.pad(ImageOps.exif_transpose(im).convert('RGB'),(64,64),color='#ecf0f3')
    ids=(index@encode(np.asarray(frame)[None]).T).flatten().topk(5).indices.tolist()
    return [(str(LAB/'views'/(Path(catalog[keys[i]]['file']).stem+'-0.jpg')),keys[i]) for i in ids]

def select_match(key):
    row=visual_index()[1][key]
    root=new_export('kolmo')
    recipe=root/'recipe.json'
    recipe.write_text(json.dumps(row['recipe'],indent=2))
    glb=root/'drawing.glb'
    glb.write_bytes((LAB/row['file']).read_bytes())
    return str(glb),str(recipe),str(glb)

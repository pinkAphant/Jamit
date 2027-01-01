from pathlib import Path
from jamit_exports import new_export, EXPORTS
from functools import lru_cache
import json
from PIL import Image,ImageOps
import numpy as np
LAB=Path(__file__).resolve().parents[1]/'AI/kolmo-lab'
@lru_cache
def visual_index():
    import torch
    from torch import nn
    layers=[]
    for a,b in [(3,32),(32,64),(64,96),(96,128)]:
        layers.extend([nn.Conv2d(a,b,3,padding=1,bias=False),nn.BatchNorm2d(b),nn.GELU(),nn.MaxPool2d(2)])
    net=nn.Sequential(*layers,nn.AdaptiveAvgPool2d(2),nn.Flatten(),nn.Linear(512,128))
    net.load_state_dict(torch.load(LAB/'kolmo-views.pt',map_location='cpu',weights_only=True))
    net.eval()
    def encode(array):
        with torch.inference_mode():
            x=torch.tensor(array).permute(0,3,1,2).float()/255
            return nn.functional.normalize(net(x-torch.tensor([.925,.941,.953])[None,:,None,None]),dim=1)
    keys=[k for k,_ in json.loads((LAB/'pairs.json').read_text())[::2]]
    catalog={r['recipe']['archetype']:r for r in json.loads((LAB/'catalog.json').read_text())['results'] if 'parameters' not in r['recipe']}
    features=encode(np.load(LAB/'pairs.npy')[::2])
    return keys,catalog,features,encode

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

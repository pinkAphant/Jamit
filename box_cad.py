"""Turn the predicted occupancy into disjoint editable CAD boxes."""
from pathlib import Path
import numpy as np
import hashlib,json
from functools import lru_cache

OUT=Path(__file__).resolve().parent/'exports/catalog/box-pilot'

def cuboids(grid):
    remaining=grid.copy()
    for origin in np.argwhere(grid):
        if not remaining[tuple(origin)]:continue
        end=origin+1
        for axis in (0,2,1):
            while end[axis]<grid.shape[axis]:
                slab=[slice(i,j) for i,j in zip(origin,end)]
                slab[axis]=end[axis]
                if not remaining[tuple(slab)].all():break
                end[axis]+=1
        remaining[tuple(slice(i,j) for i,j in zip(origin,end))]=False
        yield origin,end

def document(pred,extent=1.0,color='#497d91'):
    n=round((len(pred)-3)**(1/3))
    if not np.isfinite(pred).all() or not .01<=extent<=100:
        raise ValueError('Check model output and extent')
    grid=pred[:-3].reshape(n,n,n)>0
    occupied=np.argwhere(grid)
    if not len(occupied):raise ValueError('No occupied cells predicted')
    lo=occupied.min(0); high=occupied.max(0)+1
    pitch=np.exp(pred[-3:].astype(float)-max(pred[-3:]))
    pitch*=extent/max((high-lo)*pitch)
    origin=((lo+high)/2)*pitch
    origin[1]=lo[1]*pitch[1]
    solids=[]
    for i,(start,end) in enumerate(cuboids(grid)):
        solids.append(dict(name=f'block_{i}',kind='box',size=((end-start)*pitch).round(8).tolist(),
                           at=(((start+end)/2)*pitch-origin).round(8).tolist(),color=color))
    return dict(name='Image reconstruction',bodies=[dict(id='Base',motion='fixed',density=650,solids=solids)])

@lru_cache
def network():
    from box_model import model,torch
    net=model()
    net.load_state_dict(torch.load(OUT/'box.pt',map_location='cpu',weights_only=True))
    return net.eval()

def generate(photo,extent):
    from PIL import Image,ImageOps
    from box_model import torch,normalize
    if not photo: raise ValueError('Upload an image')
    with Image.open(photo) as im:
        frame=ImageOps.pad(ImageOps.exif_transpose(im).convert('RGB'),(64,64),
                           method=Image.Resampling.LANCZOS,color='#ecf0f3')
    with torch.inference_mode():
        pred=network()(normalize(torch.tensor(np.array(frame)[None])))[0].numpy()
    return document(pred,float(extent))

if __name__=='__main__':
    examples=json.loads((OUT/'examples.json').read_text())
    predictions=np.load(OUT/'predictions.npy')
    with (OUT/'documents.jsonl').open('w') as f:
        for row,pred in zip(examples,predictions,strict=True):
            if not (pred[:-3]>0).any():continue
            grid=pred[:-3].reshape(24,24,24)>0
            check=np.zeros_like(grid,dtype=int)
            for a,b in cuboids(grid):
                check[tuple(slice(i,j) for i,j in zip(a,b))]+=1
            assert np.array_equal(check,grid)
            doc=document(pred)
            print(json.dumps(dict(id=row['id'],document=doc,sha=hashlib.sha256(pred.tobytes()).hexdigest())),file=f)

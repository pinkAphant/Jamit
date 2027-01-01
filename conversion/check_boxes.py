"""Check actual proportions at a shared longest dimension, with both objects floor aligned."""
import numpy as np
import json
from box_model import OUT,load,N
from box_cad import document

def occupancy(grid,aspect):
    # Equal world-space voxel spacing. Center horizontal axes, seat vertical Y.
    pos=(np.arange(64)+.5)/64
    idx=[]
    valid=[]
    for i,a in enumerate(aspect/aspect.max()):
        offset=.5 if i!=1 else 0.
        cell=np.floor(((pos-offset)/a+offset)*N).astype(int)
        valid.append((cell>=0)&(cell<N))
        idx.append(cell.clip(0,N-1))
    return grid[np.ix_(*idx)].astype(bool)&valid[0][:,None,None]&valid[1][None,:,None]&valid[2][None,None,:]

rows,x,g,d=load()
known={np.packbits(t).tobytes() for t,r in zip(g,rows) if not r['valid']}
results=[]
for (r,t,size),p in zip([(r,t,s) for r,t,s in zip(rows,g,d) if r['valid']],np.load(OUT/'predictions.npy'),strict=True):
    a=occupancy(t,size)
    v=p[:-3].reshape(N,N,N)>0
    low=np.argwhere(v).min(0);high=np.argwhere(v).max(0)+1
    scale=np.exp(p[-3:])
    def sample(i):
        q=(np.arange(64)+.5)/64
        m=max((high-low)*scale)
        center=(low[i]+high[i])/2 if i!=1 else low[i]
        return np.floor((q-(.5 if i!=1 else 0))*m/scale[i]+center).astype(int)
    indices=[sample(i) for i in range(3)]
    b=np.pad(v,1)[np.ix_(*[(i+1).clip(0,N+1) for i in indices])]
    results.append(dict(id=r['id'],iou=float((a&b).sum()/(a|b).sum()),seen=np.packbits(t).tobytes() in known,boxes=len(document(p)['bodies'][0]['solids'])))
novel=[r for r in results if not r['seen']]
report=dict(heldout=len(results),novel_grids=len(novel),mean_iou=np.mean([r['iou'] for r in results]),novel_iou=np.mean([r['iou'] for r in novel]),below_025=sum(r['iou']<.25 for r in results))
print(report)
(OUT/'proportions.json').write_text(json.dumps(dict(summary=report,items=results),indent=2))

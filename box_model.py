"""Single-image reconstruction for static, axis-aligned box assemblies."""
from pathlib import Path
import gzip,json
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ROOT=Path(__file__).resolve().parent/'exports/catalog'
CLEAN=ROOT/'clean'
OUT=ROOT/'box-pilot'
N=24

def model():
    layers=[]
    for a,b in [(3,32),(32,64),(64,96),(96,128)]:
        layers.extend([nn.Conv2d(a,b,3,padding=1,bias=False),nn.BatchNorm2d(b),nn.GELU(),nn.MaxPool2d(2)])
    return nn.Sequential(*layers,nn.Flatten(),nn.Linear(2048,384),nn.LayerNorm(384),nn.GELU(),
                         nn.Dropout(.15),nn.Linear(384,N**3+3))

def normalize(x):
    return x.permute(0,3,1,2).float()/255-x.new_tensor([236,240,243]).float()[None,:,None,None]/255

def voxelize(boxes):
    centers=np.array([s.get('at',[0,0,0]) for s in boxes])
    half=np.array([s['size'] for s in boxes])/2
    low=(centers-half).min(0)
    dims=(centers+half).max(0)-low
    grid=np.zeros((N,N,N),dtype=np.uint8)
    for a,b in zip(centers-half,centers+half):
        start=np.rint((a-low)*N/dims).astype(int).clip(0,N-1)
        end=np.maximum(start+1,np.rint((b-low)*N/dims).astype(int))
        grid[tuple(slice(i,j) for i,j in zip(start,end))]=1
    return grid,dims

def load():
    rows=[json.loads(s) for s in (CLEAN/'selected.jsonl').read_text().splitlines()]
    index={r['id']:i for i,r in enumerate(rows)}
    ids=[]; grids=[]; sizes=[]
    with gzip.open(ROOT/'editable.jsonl.gz','rt',encoding='utf8') as stream:
        for line in stream:
            r=json.loads(line); key=r['asset'][:-4]
            if key not in index:continue
            bodies=r['document']['bodies']
            if len(bodies)!=1 or bodies[0].get('joint'):continue
            solids=bodies[0]['solids']
            if not 1<=len(solids)<=32 or any(s['kind']!='box' or s.get('quat') for s in solids):continue
            grid,dims=voxelize(solids)
            ids.append(index[key]);grids.append(grid);sizes.append(dims)
    x=np.load(CLEAN/'pairs.npy',mmap_mode='r')[2*np.array(ids)]
    return [rows[i] for i in ids],x,np.array(grids),np.array(sizes)

def train():
    OUT.mkdir(exist_ok=True)
    torch.manual_seed(82)
    torch.set_float32_matmul_precision('high')
    rows,x,g,d=load()
    print('Loaded',len(rows),torch.cuda.get_device_name(),flush=True)
    x=normalize(torch.from_numpy(x).cuda())
    g=torch.from_numpy(g).cuda().float().flatten(1)
    d=torch.tensor(d,dtype=torch.float32,device='cuda')
    aspect=(d/d.amax(1,keepdim=True)).log()
    test=torch.tensor([r['valid'] for r in rows],device='cuda')
    tr=torch.where(~test)[0]; va=torch.where(test)[0]
    net=model().cuda()
    encoder=nn.Sequential(*list(net.children())[:16],nn.AdaptiveAvgPool2d(2),nn.Flatten(),nn.Linear(512,128)).cuda()
    encoder.load_state_dict(torch.load(CLEAN/'retrieval.pt',map_location='cuda',weights_only=True))
    encoder.eval()
    with torch.no_grad():
        feats=F.normalize(torch.cat([encoder(b) for b in x.split(64)]),dim=1)
        nearest=tr[(feats[va]@feats[tr].T).argmax(1)]
    opt=torch.optim.AdamW(net.parameters(),lr=.001)
    schedule=torch.optim.lr_scheduler.CosineAnnealingLR(opt,45)
    for epoch in range(45):
        net.train()
        for ids in tr[torch.randperm(len(tr))].split(48):
            inp=x[ids]*(.85+.3*torch.rand(len(ids),1,1,1,device='cuda'))+.009*torch.randn_like(x[ids])
            pred=net(inp)
            logits=pred[:,:-3]; p=logits.sigmoid(); y=g[ids]
            dice=(2*(p*y).sum(1)+1)/(p.sum(1)+y.sum(1)+1)
            loss=F.binary_cross_entropy_with_logits(logits,y)+1-dice.mean()+.25*F.smooth_l1_loss(pred[:,-3:],aspect[ids])
            opt.zero_grad(set_to_none=True);loss.backward();opt.step()
        schedule.step()
        if epoch%10==0:print(epoch,float(loss.detach()),flush=True)
    net.eval()
    with torch.no_grad():
        pred=torch.cat([net(b) for b in x[va].split(32)])
    y=g[va].bool()
    def iou(a):return (a&y).sum(1)/(a|y).sum(1)
    scores=iou(pred[:,:-3]>0);baseline=iou(g[nearest].bool())
    metrics=dict(device=torch.cuda.get_device_name(),epochs=45,train=len(tr),heldout=len(va),resolution=N,
        mean_normalized_iou=scores.mean().item(),median_normalized_iou=scores.median().item(),
        retrieval_mean_normalized_iou=baseline.mean().item(),wins=int((scores>baseline).sum()),
        empty=int((pred[:,:-3]>0).sum(1).eq(0).sum()))
    print(metrics,flush=True)
    torch.save(net.cpu().state_dict(),OUT/'box.pt')
    (OUT/'metrics.json').write_text(json.dumps(metrics,indent=2))
    np.save(OUT/'predictions.npy',pred.cpu().numpy())
    (OUT/'examples.json').write_text(json.dumps([dict(**rows[idx],iou=float(score),baseline=float(base)) for idx,score,base in zip(va.tolist(),scores.tolist(),baseline.tolist())],indent=2))

if __name__=='__main__':train()

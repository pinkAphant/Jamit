"""Cross-view retrieval pilot. Both views of any held-out shape stay out of training."""
from inventory import *
import torch,numpy as np
from torch import nn
from torch.nn import functional as F
torch.manual_seed(97)
torch.set_float32_matmul_precision('high')
root=OUT/'clean'
rows=list(lines(root/'selected.jsonl'))
x=torch.from_numpy(np.load(root/'pairs.npy')).cuda().permute(0,3,1,2).float()/255
x-=x.new_tensor([.925,.941,.953])[None,:,None,None]
valid=torch.tensor([r['valid'] for r in rows],device='cuda')
tr,va=(torch.where(v)[0] for v in (~valid,valid))
layers=[]
for a,b in [(3,32),(32,64),(64,96),(96,128)]:
    layers.extend([nn.Conv2d(a,b,3,padding=1,bias=False),nn.BatchNorm2d(b),nn.GELU(),nn.MaxPool2d(2)])
net=nn.Sequential(*layers,nn.AdaptiveAvgPool2d(2),nn.Flatten(),nn.Linear(512,128)).cuda().to(memory_format=torch.channels_last)
opt=torch.optim.AdamW(net.parameters(),lr=.001)
def embed(x):return F.normalize(net(x).float(),dim=1)
@torch.no_grad()
def evaluate():
    net.eval()
    gallery=torch.cat([embed(b) for b in x[::2].split(128)])
    query=torch.cat([embed(b) for b in x[va*2+1].split(128)])
    hits=(query@gallery.T).topk(5).indices==va[:,None]
    return dict(top1=int(hits[:,0].sum()),top5=int(hits.any(1).sum()))
report=dict(gpu=torch.cuda.get_device_name(),gallery=len(rows),train=len(tr),heldout=len(va),initial=evaluate())
print(report,flush=True)
for epoch in range(12):
    net.train()
    for ids in tr[torch.randperm(len(tr),device='cuda')].split(128):
        b=torch.cat([x[ids*2],x[ids*2+1]])
        with torch.autocast('cuda',dtype=torch.bfloat16):
            z=embed(b*(.8+.4*torch.rand(len(b),1,1,1,device='cuda'))+.013*torch.randn_like(b))
        a,c=z.chunk(2)
        sim=a@c.T/.07
        y=torch.arange(len(ids),device='cuda')
        loss=(F.cross_entropy(sim,y)+F.cross_entropy(sim.T,y))/2
        opt.zero_grad(set_to_none=True);loss.backward();opt.step()
    print(epoch+1,float(loss.detach()),flush=True)
report.update(epochs=12,final=evaluate())
print(report,flush=True)
torch.save(net.cpu().state_dict(),root/'retrieval.pt')
(root/'metrics.json').write_text(json.dumps(report,indent=2))

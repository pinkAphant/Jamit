import torch,json,numpy as np
import torch.nn as nn,torch.nn.functional as F
torch.manual_seed(97)
device='cuda' if torch.cuda.is_available() else 'cpu'
x=torch.tensor(np.load('pairs.npy'),device=device).permute(0,3,1,2).float()/255
x=x-torch.tensor([.925,.941,.953],device=device)[None,:,None,None]
meta=json.load(open('pairs.json'))[::2]
tr=torch.tensor([i for i,(_,test) in enumerate(meta) if not test],device=device)
va=torch.tensor([i for i,(_,test) in enumerate(meta) if test],device=device)
layers=[]
for a,b in [(3,32),(32,64),(64,96),(96,128)]:
 layers.extend([nn.Conv2d(a,b,3,padding=1,bias=False),nn.BatchNorm2d(b),nn.GELU(),nn.MaxPool2d(2)])
net=nn.Sequential(*layers,nn.AdaptiveAvgPool2d(2),nn.Flatten(),nn.Linear(512,128)).to(device)
opt=torch.optim.AdamW(net.parameters(),lr=.001)
def embed(im):return F.normalize(net(im),dim=1)
@torch.no_grad()
def evaluate(ids):
 net.eval()
 sim=embed(x[ids*2+1])@embed(x[::2]).T
 order=sim.argsort(1,descending=True)
 return dict(n=len(ids),top1=int((order[:,0]==ids).sum()),top5=int((order[:,:5]==ids[:,None]).any(1).sum()))
initial=evaluate(va)
for epoch in range(40):
 net.train()
 for idx in tr[torch.randperm(len(tr))].split(64):
  batch=torch.cat([x[2*idx],x[2*idx+1]])
  aug=batch*(.85+.3*torch.rand(len(batch),1,1,1,device=device))+.016*torch.randn_like(batch)
  a,b=embed(aug).chunk(2)
  s=a@b.T/.07;target=torch.arange(len(idx),device=device)
  loss=(F.cross_entropy(s,target)+F.cross_entropy(s.T,target))*.5
  opt.zero_grad();loss.backward();opt.step()
res=dict(device=device,epochs=40,initial=initial,train=evaluate(tr),heldout=evaluate(va),gallery=len(meta))
print(res);json.dump(res,open('vision-metrics.json','w'),indent=2)
torch.save(net.cpu().state_dict(),'kolmo-views.pt')

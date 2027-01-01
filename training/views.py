import numpy as np,json,struct,math
from PIL import Image,ImageDraw
from pathlib import Path
def triangles(file):
 b=Path(file).read_bytes()
 n=struct.unpack_from('<I',b,12)[0];g=json.loads(b[20:20+n])
 def read(i):
  a=g['accessors'][i];v=g['bufferViews'][a['bufferView']]
  k={'VEC3':3,'SCALAR':1}[a['type']]
  dtype=np.dtype({5126:'<f4',5123:'<u2',5125:'<u4',5121:'u1'}[a['componentType']])
  return np.ndarray((a['count'],k),dtype,b,28+n+v.get('byteOffset',0)+a.get('byteOffset',0),strides=(v.get('byteStride',k*dtype.itemsize),dtype.itemsize))
 pts=[];cols=[]
 def walk(i,parent):
  nd=g['nodes'][i];T=np.eye(4)
  if 'matrix' in nd:T=np.array(nd['matrix']).reshape(4,4).T
  else:
   x,y,z,w=nd.get('rotation',[0,0,0,1])
   T[:3,:3]=np.array([[1-2*y*y-2*z*z,2*x*y-2*z*w,2*x*z+2*y*w],[2*x*y+2*z*w,1-2*x*x-2*z*z,2*y*z-2*x*w],[2*x*z-2*y*w,2*y*z+2*x*w,1-2*x*x-2*y*y]])*nd.get('scale',[1,1,1])
   T[:3,3]=nd.get('translation',[0,0,0])
  T=parent@T
  for child in nd.get('children',[]):walk(child,T)
  if 'mesh' not in nd:return
  for p in g['meshes'][nd['mesh']]['primitives']:
   if p.get('mode',4)!=4:continue
   v=read(p['attributes']['POSITION'])@T[:3,:3].T+T[:3,3]
   f=(v[read(p['indices']).ravel()] if 'indices' in p else v).reshape(-1,3,3)
   m=g['materials'][p['material']] if 'material' in p else {}
   col=m.get('pbrMetallicRoughness',{}).get('baseColorFactor',[.45,.55,.65,1])
   if col[3]<.1:continue
   pts.append(f);cols.append(np.tile(np.array(col[:3])**(1/2.2),(len(f),1)))
 for i in g['scenes'][g.get('scene',0)]['nodes']:walk(i,np.eye(4))
 return np.concatenate(pts),np.concatenate(cols)
def render(file):
 pts,col=triangles(file)
 n=np.cross(pts[:,1]-pts[:,0],pts[:,2]-pts[:,0])
 n/=np.maximum(np.linalg.norm(n,axis=1,keepdims=True),1e-12)
 rgb=np.clip(col*(.44+.56*abs(n@[-.36,.84,.4]))[:,None]*255,0,255).astype('uint8')
 for j,a in enumerate([.67,2.25]):
  s,c=math.sin(a),math.cos(a)
  q=pts@np.array([[c,.38*s,.925*s],[0,-.925,.38],[-s,.38*c,.925*c]])
  xy=q[:,:,:2];lo=xy.min((0,1));hi=xy.max((0,1))
  xy=(xy-(lo+hi)/2)*(550/max(hi-lo))+320
  im=Image.new('RGB',(640,640),'#ecf0f3');draw=ImageDraw.Draw(im)
  for i in q[:,:,2].mean(1).argsort():draw.polygon(xy[i].ravel().tolist(),fill=tuple(rgb[i]))
  im=im.resize((320,320),Image.Resampling.LANCZOS)
  assert np.std(np.asarray(im).astype(float))>4
  im.save('views/'+Path(file).stem+'-'+str(j)+'.jpg',quality=93)
if __name__=='__main__':
 Path('views').mkdir(exist_ok=True)
 for r in json.load(open('catalog.json'))['results']:
  try:render(r['file'])
  except Exception as e: print(r['file'],str(e),flush=True)

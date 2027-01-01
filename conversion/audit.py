"""Measure rendered GLBs independently from CAD metadata, including native meshes."""
from inventory import *
import sys,os
os.environ['OPENBLAS_NUM_THREADS']='1'
sys.path.insert(0,str(HOME/'training'))
from views import triangles,Image,ImageDraw,np,math
from concurrent.futures import ProcessPoolExecutor
folder=OUT/'audit'
folder.mkdir(exist_ok=True)
def audit(file):
    result=dict(glb=file)
    try:
        pts,col=triangles(OUT/'glb'/file)
        if not np.isfinite(pts).all():raise ValueError('nonfinite vertices')
        low=pts.min((0,1));high=pts.max((0,1))
        v=high-low
        normal=np.cross(pts[:,1]-pts[:,0],pts[:,2]-pts[:,0])
        length=np.linalg.norm(normal,axis=1)
        good=length>1e-12
        if not good.any():raise ValueError('no nondegenerate triangles')
        result.update(mm=(v[[0,2,1]]*1000).round(3).tolist(),floor=round(low[1]*1000,3),faces=len(pts),degenerate=int((~good).sum()))
        # Fingerprint independent of triangle order, winding and translation.
        a=np.rint((pts-low)*1e5).astype('<i8').reshape(-1,3,3)
        def sorted_rows(t):
            return t[np.lexsort(t.T)]
        result['shape']=hashlib.sha256(sorted_rows(a.reshape(-1,3)).tobytes()).hexdigest()
        rgb=np.clip(col*(.44+.56*abs((normal/np.maximum(length[:,None],1e-12))@[-.36,.84,.4]))[:,None]*255,0,255).astype('uint8')
        for j,angle in enumerate([.67,2.25]):
            s,c=math.sin(angle),math.cos(angle)
            q=pts@np.array([[c,.38*s,.925*s],[0,-.925,.38],[-s,.38*c,.925*c]])
            xy=q[:,:,:2];lo=xy.min((0,1));hi=xy.max((0,1))
            xy=(xy-(lo+hi)/2)*(278/max(hi-lo))+160
            im=Image.new('RGB',(320,320),'#ecf0f3');draw=ImageDraw.Draw(im)
            coords=xy.reshape(-1,6).tolist();colors=rgb.tolist()
            for i in q[:,:,2].mean(1).argsort():draw.polygon(coords[i],fill=tuple(colors[i]))
            im=im.resize((160,160),Image.Resampling.LANCZOS)
            result['contrast'+str(j)]=round(float(np.std(np.asarray(im,dtype=float)-[236,240,243])),2)
            im.save(folder/(file[:-4]+f'-{j}.jpg'),quality=92)
    except Exception as exc:result['error']=repr(exc)[:180]
    return result
if __name__=='__main__':
    names=sorted({r['glb'] for r in lines(OUT/'index.jsonl')})
    with ProcessPoolExecutor(9) as pool,(OUT/'audit.jsonl').open('w') as f:
        for i,r in enumerate(pool.map(audit,names,chunksize=8)):
            print(json.dumps(r),file=f)
            if i%250==0:f.flush();print(i,flush=True)

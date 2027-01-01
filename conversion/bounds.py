from inventory import *
import sys
sys.path.insert(0,str(HOME/'training'))
from views import triangles,np
orders={r['id']:r for r in lines(CW/'docs/metropolis-work-orders/mega_wishlist_queue.jsonl')}
def check():
    for r in lines(OUT/'replacements.jsonl'):
        order=orders[r['id']]
        points,_=triangles(OUT/'glb'/r['glb'])
        size=np.ptp(points,axis=(0,1))[[0,2,1]]*1000
        if not np.allclose(size,order['dims_mm'],atol=.1) or abs(points[:,:,1].min())>.0001:raise ValueError((r['id'],size))
        if r['joints']!=len(order['joints']):raise ValueError(r['id'])
        yield dict(**r,mm=size.round(3).tolist(),triangles=len(points),budget=order['tri_budget'])
save('verified.jsonl',check())
print(collections.Counter(r['triangles']>r['budget'] for r in lines(OUT/'verified.jsonl')))

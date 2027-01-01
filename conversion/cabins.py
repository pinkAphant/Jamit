"""Re-author the three broken C12 cabin sketches. SI metres, Y up, open doorways."""
from inventory import *
from math import sin, cos, pi
def cabin(r):
    k=r['id']
    if k=='hf_c12_log_cabin_3x3':
        parts=[dict(kind='box',name='floor',size=[3,.15,3],at=[0,.075,0],color='#583d30')]
        for i in range(8):
            for sign in [-1,1]:
                for along in [True,False]:
                    parts.append(dict(kind='cylinder',name='log_'+str(len(parts)),radiusBottom=.125,radiusTop=.125,height=3,
                        at=[0 if along else sign*1.375,.275+.25*i,sign*1.375 if along else 0],
                        quat=[0 if along else .70710678,0,.70710678 if along else 0,.70710678],color=['#815133','#a97345'][i%2]))
        angle=.32
        for sign in [-1,1]:
            parts.append(dict(kind='box',name='roof_'+str(sign+1),size=[1.7,.1,3.3],
                at=[sign*.85*cos(angle),2.2+.85*sin(angle),0],quat=[0,0,-sign*sin(angle/2),cos(angle/2)],color='#41453d'))
        return dict(id=k,sha=r['sha'],document=dict(name=k,bodies=[dict(id='Base',motion='fixed',density=600,solids=parts)]),approximations={'reauthored_cabin':1})
    hexagon=k.endswith('_v2')
    repair=k.endswith('_repair')
    count=6 if hexagon else 4
    roof=3.6 if hexagon else 3 if repair else 2.9
    radius=1.5*cos(pi/count) if hexagon else 1.5
    width=1.5 if hexagon else 3
    parts=[]
    def box(label,x,y,z,w,h,d,color,angle=0):
        parts.append(dict(kind='box',name=label+'_'+str(len(parts)),at=[x*cos(angle)+z*sin(angle),y,z*cos(angle)-x*sin(angle)],size=[w,h,d],quat=[0,sin(angle/2),0,cos(angle/2)],color=color))
    def slab(label,y,h,scale,color):
        if hexagon:
            parts.append(dict(kind='profile',quat=[.7071067811865476,0,0,.7071067811865476],name=label,profile=dict(kind='polygon',outline=[[scale*1.5*cos(i*pi/3),scale*1.5*sin(i*pi/3)] for i in range(6)]),depth=h,at=[0,y,0],color=color))
        else:box(label,0,y,0,3*scale,h,3*scale,color)
    slab('base',.05,.1,1,'#513828')
    for i in range(count):
        a=i*2*pi/count
        for j in range(16):
            y=.175+.15*j
            gap=.9 if i==0 and j<14 else .84 if i==1 and 6<=j<12 else 0
            bark=('#614534','#986743')[j%2] if repair else ('#83512e','#b27c47')[j%2]
            for side in ([-1,1] if gap else [0]):
                box('log',side*(width+gap)/4,y,radius-.075,(width-gap)/2 if gap else width,.15,.15,bark,a)
        box('post',width/2-.1,1.3,radius-.1,.18,2.4,.18,'#543422',a)
    box('sill',0,.98,radius-.09,1,.04,.22,'#d8a853',2*pi/count)
    for i in range(5):
        step=(roof-2.5)/5
        slab('roof_'+str(i),2.5+step*(i+.5),step,1-.16*i,'#e0ebef' if hexagon else '#403935')
    return dict(id=k,sha=r['sha'],document=dict(name=k,bodies=[dict(id='Base',motion='fixed',density=600,solids=parts)]),approximations={'reauthored_cabin':1})
save('cabins.jsonl',(cabin(r) for r in lines(OUT/'sources.jsonl') if r['id'].startswith('c12_log_cabin_3x3_hf') or r['id']=='hf_c12_log_cabin_3x3'))

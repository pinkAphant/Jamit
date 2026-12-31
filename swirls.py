"""A little family of spiralling KHR3 lofts."""
from math import sin,cos,tau
from pathlib import Path
from khr3 import body,document,solid,compile_glb
from cabinet import ball

def swirl(name,x,z,scale,color,face=False):
    # Round successive lobes and curl the tip toward the left.
    profile=[(0,.69),(.04,.84),(.13,.96),(.23,1),(.32,.998),(.42,.95),(.51,.86),(.565,.72),
             (.61,.795),(.70,.84),(.8,.83),(.91,.77),(1,.66),(1.04,.53),
             (1.11,.605),(1.21,.63),(1.32,.60),(1.41,.53),(1.48,.39),
             (1.53,.29),(1.59,.34),(1.67,.35),(1.77,.31),(1.86,.22),(1.94,.13),(2.025,.06),(2.09,.012)]
    rings=[]
    for y,r in profile:
        ring=[]
        for i in range(56):
            a=tau*i/56
            tip=max(0,(y-1.55)/.54)
            bend=.06*sin(5*y)-.3*tip**3
            h=y+.055*sin(a+3.7*y)*min(1,y*4,r*4)
            ring.append([x+scale*(bend+r*cos(a)),scale*h,z+scale*r*sin(a)])
        rings.append(ring)
    parts=[solid('loft',rings=rings,color=color,roughness=.53,colliderMode='convexHull')]
    if face:
        for s in (-1,1):
            parts.extend([ball('#fff9e9',(s*.292,.92,.686),.208),
                          ball('#211730',(s*.287,.93,.82),.109),
                          ball('#ffffff',(s*.287-.033,.973,.913),.028)])
        parts.append(solid('sweep',section=dict(kind='circle',radius=.027),
            path=dict(kind='spline',controlPoints=[[.15*t,.675+.068*t*t,.837-.016*t*t] for t in [-1,-.5,0,.5,1]],segments=16),color='#311629'))
    return body(name,*parts,motion='dynamic',density=300)

def poop():
    return document('Pile of poop', swirl('Big',0,0,1,'#904724',True),
                    swirl('Left',-1.13,.82,.43,'#af5b2e'), swirl('Right',1.19,.59,.38,'#803b21'),
                    swirl('Tiny',.66,1.12,.23,'#b46334'))


if __name__ == '__main__':
    Path('swirls.glb').write_bytes(compile_glb(poop()))

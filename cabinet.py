"""Build an articulated cabinet entirely headlessly with Python KHR3."""
from pathlib import Path
from khr3 import box, body, document, solid, compile_glb, read_glb

ink='#252239'
wood='#cf7544'
cream='#ffdfa1'
def block(color, loc, size):
    return box(*size, at=list(loc),color=color)
def ball(color,loc,r):
    return solid('sphere',radius=r,at=list(loc),color=color)
def tube(color,loc,r,h,top=None):
    return solid('cylinder',at=list(loc),radiusBottom=r,radiusTop=top or r,height=h,color=color)

def cabinet(color='#ffaf32', shelves=1):
    frame=[block(wood,(0,1.33,-.464),(2.78,1.9,.048))]
    for side in [-1,1]:
        frame.append(block(color,(side*1.445,1.33,0),(.11,1.9,1)))
        for z in [-.34,.34]:
            frame.append(tube(wood,(side*1.28,.13,z),.078,.26,.12))
    for y in [.32,2.34]:
        frame.append(block(color,(0,y,0),(3.06,.12,1.04)))
    for i in range(shelves):
        frame.append(block(cream,(0,.38+1.9*(i+1)/(shelves+1),.02),(2.78,.072,.92)))
    doors=[]
    for s,name in [(-1,'Left'),(1,'Right')]:
        x=s*.747
        parts=[block(color,(x,1.33,.58),(1.478,1.976,.099))]
        for offset in [-.666,.666]:
            parts.append(block(color,(x+offset,1.33,.65),(.132,1.962,.041)))
        for y in [.415,2.245]:
            parts.append(block(color,(x,y,.65),(1.2,.132,.041)))
        parts.extend([block(ink,(s*.189,1.33,.667),(.066,.066,.08)),ball(ink,(s*.189,1.33,.731),.083)])
        doors.append(body(name,*parts,motion='dynamic',density=520,
            joint=dict(parent='Frame',kind='revolute',anchor=dict(worldPivot=[s*1.486,1.33,.67],worldAxis=[0,s,0]),rangeDeg=[0,110],damping=2,enableCollision=False)))
    return document('Double door cabinet',body('Frame',*frame,motion='fixed'),*doors)

if __name__=='__main__':
    model=cabinet()
    data=compile_glb(model)
    assert read_glb(data)['document']==model
    Path('cabinet.glb').write_bytes(data)
    print('Verified CAD round trip:',len(data),'bytes')

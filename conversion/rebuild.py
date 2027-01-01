"""Original stylized CAD rebuilds from failed work orders. No source execution."""
from inventory import *
from math import pi,sin,cos
steel='#353d47';rubber='#1d2128';glass='#88baca';oak='#995834';gold='#e7af50';red='#c64341';white='#f7ebcd';green='#319a78'
palette=[red,gold,green,glass,'#9c67ab','#e98194']
def design(order):
    k=order['id']
    w,d,h=[v/1000 for v in order['dims_mm']]
    base=[];moving=[];joint=order['joints'];pivot=[0,.5,0];axis=[1,0,0]
    def has(*words):return any(t in k for t in words)
    def box(name,x,y,z,a,b,c,color=steel,m=False):
        target=moving if m else base
        target.append(dict(kind='box',name=name+'_'+str(len(base)+len(moving)),at=[x,y,z],size=[a,b,c],color=color))
    def wheels(m=False):
        for i in [-1,1]:
            for j in [-1,1]:
                x=i*.436;z=j*.325
                for t in range(3):
                    box('tire',x,.185,z,.128,[.37,.31,.21][t],[.085,.126,.157][t],rubber,m and j==1)
                box('hub',i*.5,.185,z,.013,.16,.072,gold,m and j==1)
    def legs(height,color=oak):
        for i in [-1,1]:
            for j in [-1,1]:box('leg',.414*i,height/2,.4*j,.09,height,.1,color)
    def ring(name,x,y,z,rx,rz,thick,tall,color,n=16):
        for i in range(n):
            t=2*pi*i/n
            box(name,x+rx*cos(t),y,z+rz*sin(t),thick,tall,thick,color)
    def tier(name,x,y,z,width,height,depth,color):
        levels=[.66,.91,1,.92,.68]
        if has('cornucopia'):levels=[.78,1,.71]
        if has('carton_12'):levels=[1,.74]
        if has('triangle_rack','wedding'):levels=[1]
        for i,s in enumerate(levels):
            box(name,x,y+height*(i+.5)/len(levels),z,width*s,height/len(levels),depth*s,color)
    if has('roadtrip','offroad','kart_','forklift'):
        paint=oak if has('rust','woodie') else rubber if has('hearse','limousine') else gold if has('forklift','baja','kart') else green if has('jeep','halftrack') else red
        pickup=has('truck','pickup','tipper','forklift')
        wheels()
        box('chassis',0,.29,0,.74,.18,.97,steel)
        box('hood',0,.48,.34,.85,.23,.30,paint)
        box('grille',0,.43,.495,.55,.13,.02,rubber)
        for i in [-1,1]:
            box('lamp',i*.344,.51,.497,.113,.09,.024,white)
            box('fender',i*.405,.397,0,.085,.115,.91,paint)
        z=.095 if pickup else -.075
        length=.29 if pickup else .55
        box('cab',0,.56,z,.78,.28,length,paint)
        box('windows',0,.81,z,.72,.27,length-.04,glass)
        for i in [-1,1]:
            for j in [-1,1]:box('pillar',i*.35,.81,z+j*(length/2-.02),.04,.28,.032,paint)
        if not has('drop_top','kart'):box('roof',0,.968,z,.795,.064,length+.01,paint)
        if has('limousine','hearse','woodie'):
            for i in [-1,1]:
                for j in [-1,0,1]:box('divider',i*.36,.82,z+.12*j,.02,.255,.018,gold if has('hearse') else paint)
        if has('halftrack'):
            for i in [-1,1]:box('track',i*.432,.162,-.19,.136,.324,.605,rubber)
        if has('forklift'):
            axis=[0,1,0];pivot=[0,.1,.5]
            for i in [-1,1]:
                box('mast',i*.27,.51,.45,.07,.98,.07,steel)
                box('fork',i*.22,.064,.62,.11,.045,.47,steel,True)
            box('carriage',0,.173,.46,.75,.25,.06,steel,True)
        elif has('kart'):
            pivot=[0,.86,.18];axis=[0,0,1]
            box('wheel',0,.86,.18,.32,.09,.06,rubber,True)
        elif has('jeep'):
            pivot=[0,.67,.207]
            box('screen',0,.81,.207,.704,.28,.028,glass,True)
        elif has('dump_'):
            pivot=[0,.42,-.455]
            box('bed',0,.45,-.265,.82,.08,.43,gold,True)
            for i in [-1,1]:box('side',.39*i,.66,-.265,.04,.37,.43,gold,True)
            box('back',0,.66,-.47,.82,.37,.03,gold,True)
        else:
            box('deck',0,.449,-.31,.77,.104,.33,paint)
            for i in [-1,1]:box('rail',i*.38,.559,-.31,.046,.21,.33,paint)
            pivot=[0,.48,-.48]
            if has('hatch','rear_door'):
                pivot=[0,.925,-.36]
                box('rear_glass',0,.795,-.36,.71,.26,.03,glass,True)
                box('hatch',0,.604,-.36,.71,.125,.03,paint,True)
            else:box('tailgate',0,.568,-.477,.73,.176,.043,paint,bool(joint))
    elif has('bike_','moto_') and not has('hobby'):
        pivot=[0,.69,.29];axis=[0,1,0]
        motor=has('moto_')
        for j in [-1,1]:
            for i in range(20):
                a=i*pi/10
                box('tire',0,.27+.235*cos(a),.309*j+.163*sin(a),.203 if motor else .098,.09,.061,rubber,j==1)
            for i in [-1,1]:
                box('fork',i*.119,.489,.309*j,.04,.475,.036,steel,j==1)
            box('spoke',0,.27,.309*j,.05,.47,.026,gold,j==1)
            box('spoke',0,.27,.309*j,.05,.028,.314,gold,j==1)
        box('frame',0,.558,0,.12,.11,.675,green if has('mountain','cargo') else red)
        box('stem',0,.828,.309,.087,.27,.058,steel,True)
        box('handlebar',0,.96,.309,1,.08,.054,rubber,True)
        for z in ([-.215,.06] if has('tandem') else [-.19]):
            box('post',0,.682,z,.072,.19,.05,steel)
            box('saddle',0,.781,z,.256,.083,.24 if has('banana') else .157,oak if has('retro','cruiser') else rubber)
        if motor:
            tier('engine',0,.208,0,.494,.383,.292,steel)
            tier('tank',0,.572,.092,.46,.227,.25,gold if has('vintage') else red)
            box('exhaust',.224,.322,-.16,.089,.067,.41,steel)
            if has('superbike'):tier('fairing',0,.68,.287,.503,.215,.218,glass)
        if has('cargo'):box('crate',0,.708,.183,.71,.229,.191,oak,True)
        if has('bmx'):box('peg',0,.267,-.309,.66,.064,.041,steel)
    elif has('wagon','float','kiosk','shopfront','mausoleum','prison_box','bard_stage'):
        wagon=has('wagon','float')
        if wagon:wheels()
        stone=has('mausoleum','prison')
        color=steel if stone else red if has('kiosk','wagon') else green
        box('deck',0,.372 if wagon else .055,0,1,.11,1,oak if not stone else steel)
        if has('float'):
            tier('parrot',0,.39,0,.42,.376,.7,green)
            tier('head',.098,.684,0,.308,.313,.61,red)
            box('beak',.27,.817,0,.144,.098,.26,gold)
            for i in [-1,1]:
                box('eye',.15,.87,i*.292,.039,.047,.04,rubber)
                box('wing',-.15,.524,i*.333,.387,.119,.116,glass)
        else:
            for i in [-1,1]:
                for j in [-1,1]:box('post',.43*i,.636 if wagon else .472,.43*j,.085,.46 if wagon else .795,.085,color)
            box('canopy',0,.88,0,1,.086,1,color)
            box('cap',0,.961,0,.695,.078,.717,gold if not stone else steel)
            if has('prison'):
                pivot=[-.43,.46,.43];axis=[0,1,0]
                for i in range(-4,5):
                    for j in [-1,1]:
                        box('bar',i*.09,.46,j*.43,.026,.753,.026,rubber,j==1)
                        box('side',j*.43,.46,i*.09,.026,.753,.026,rubber)
                box('brace',0,.465,.44,.83,.046,.03,steel,True)
            else:
                box('back',0,.58 if wagon else .445,-.43,.83,.412 if wagon else .81,.055,color)
                box('counter',0,.504 if wagon else .397,.337,.893,.11,.225,oak if not stone else rubber)
                for i in range(-3,4):box('frieze',i*.13,.803,.42,.107,.103,.074,white if i%2 else color)
                if has('hayride'):
                    for i in range(5):tier('apple',i*.153-.31,.565,.32,.12,.094,.106,red)
    elif has('cage','terrarium','obelisk','egg_faberge','pole_citronella','hay_bale','weather_vane'):
        box('foot',0,.065,0,1,.13,1,oak if has('hay') else steel)
        if has('hay_bale'):
            for j in range(10):box('straw',0,.05+.1*j,0,1,.099,1-abs(4.5-j)*.105,gold if j%2 else '#cc9032')
            for i in [-1,1]:box('twine',i*.27,.5,0,.03,1.009,.983,oak)
        elif has('vane','pole_'):
            box('pole',0,.51,0,.07,.91,.07,steel)
            if has('vane'):
                box('arrow',0,.836,0,1,.042,.07,gold)
                for i in range(4):box('tip',.303+.054*i,.836,0,.056,.214-i*.05,.089,gold)
                tier('orb',0,.924,0,.17,.076,.17,glass)
            else:
                tier('bucket',0,0,0,1,.274,1,oak)
                box('hook',.127,.95,0,.313,.042,.064,steel)
        elif has('obelisk'):
            box('column',0,.496,0,.58,.762,.58,rubber)
            for i in range(4):box('point',0,.868+i*.043,0,.59-i*.14,.043,.59-i*.14,red)
            for i in range(5):box('rune',0,.27+i*.107,.295,.16 if i%2 else .057,.07,.024,red)
        elif has('egg_faberge'):
            tier('enamel',0,.121,0,.905,.815,.905,glass)
            ring('gilt',0,.522,0,.42,.42,.136,.055,gold,24)
            tier('jewel',0,.918,0,.194,.089,.194,red)
        else:
            tier('core',0,.235,0,.55,.494,.55,green if has('soul','terrarium') else gold)
            for i in range(8):
                a=i*pi/4
                box('rib',.42*sin(a),.51,.42*cos(a),.055,.76,.055,gold if has('terrarium') else steel)
            box('cap',0,.92,0,.92,.084,.92,steel)
            box('knob',0,.98,0,.19,.07,.19,gold)
    elif has('hammock','aframe','repair_stand','hoist','bench','duck_house','vanity','pottery_table','dumbbell'):
        box('base',0,.056,0,1,.112,1,steel if has('hoist','stand','rack') else oak)
        for i in [-1,1]:box('upright',.43*i,.477,-.29,.065,.847,.087,oak if has('hammock','bench','duck','vanity') else steel)
        if has('hammock'):
            for i in range(-8,9):box('cloth',i*.05,.37+.007*i*i,-.29,.056,.14,.47,white if i%2 else green)
        elif has('aframe','hoist','repair_stand'):
            box('crossbar',0,.915,-.29,1,.104,.12,red)
            if has('hoist'):
                pivot=[0,.923,-.29]
                box('boom',0,.923,.07,.103,.091,.83,red,True)
                box('chain',0,.744,.45,.036,.312,.034,steel,True)
            elif has('aframe'):
                box('strap',0,.813,-.29,.042,.235,.033,steel)
                tier('bag',0,.179,-.29,.278,.554,.38,red)
            else:box('clamp',0,.895,0,.13,.16,.6,rubber)
        elif has('duck'):
            for i in [-1,1]:box('wall',i*.308,.463,0,.224,.735,.701,oak)
            for i in range(4):box('roof',0,.812+i*.065,0,1-.195*i,.071,.87,green)
            box('ramp',0,.148,.327,.35,.092,.41,gold)
        elif has('bench'):
            for i in range(5):box('slat',0,.393+.124*i,-.276,.952,.093,.095,oak)
            box('seat',0,.314,.005,.971,.081,.784,oak)
        elif has('vanity'):
            box('mirror',0,.637,-.29,.808,.58,.053,glass)
            box('desk',0,.341,0,1,.09,.96,oak)
            tier('crest',0,.885,-.29,.19,.16,.18,white)
            for i in [-1,1]:box('socket',i*.043,.968,-.193,.04,.036,.04,rubber)
        elif has('dumbbell'):
            for j in range(3):
                y=.15+.311*j
                box('shelf',0,y,0,.98,.046,.71,steel)
                for i in [-1,0,1]:
                    box('grip',i*.299,y+.106,0,.236,.035,.13,glass)
                    for t in [-1,1]:box('weight',i*.299+t*.103,y+.106,0,.061,.167,.422,rubber)
        else:
            legs(.55);box('table',0,.564,0,1,.081,1,oak)
            for i in range(5):
                tier('vase',i*.186-.372,.607,0,.161,.31-.022*(i%3),.314,palette[i])
                box('lip',i*.186-.372,.93-.022*(i%3),0,.117,.077,.21,gold)
    elif has('carton_12','milk_carton','triangle_rack','matcha','glow_stick','mug_pair','gravy','wedding','cornucopia'):
        if has('carton_12'):
            box('tray',0,.151,0,1,.301,1,white)
            for i in range(6):
                for j in [-1,1]:tier('egg',(i-2.5)*.16,.267,j*.229,.138,.531,.389,palette[i])
            pivot=[0,.832,-.475]
            box('lid',0,.904,0,1,.192,1,green,True)
            box('label',0,1.01,0,.58,.033,.563,white,True)
        elif has('triangle_rack'):
            box('rail',0,.34,.451,1,.68,.064,oak)
            for i in range(5):
                for t in [-1,1]:box('rail',t*(i+1)*.089,.34,i*.18-.36,.092,.68,.215,oak)
                for j in range(i+1):tier('ball',(j-i*.5)*.171,0,i*.18-.36,.165,1,.164,palette[(i+j)%6])
        elif has('wedding'):
            for i in range(3):
                scale=1-.223*i
                for j in range(7):
                    width=[.76,1,.98,.84,.66,.43,.2][j]*scale
                    for t in [-1,1]:box('icing',t*(width*.25+(.051 if j==0 else 0)),.155+i*.314,(j-3)*.138*scale,width*.5,.312,.142*scale,white if i%2 else '#f69496')
            tier('cherry',0,.943,0,.13,.11,.14,red)
        elif has('glow_stick'):
            tier('bucket',0,0,0,1,.561,1,steel)
            for j in range(12):
                a=j*pi/6
                box('wand',.29*sin(a),.714,.29*cos(a),.063,.55+.06*sin(3*a),.063,palette[j%6])
        elif has('cornucopia'):
            for j in range(8):tier('weave',-.42+j*.105,.06+.17*(1-j/7)**3,0,.121,.18+j*.088,.16+.119*j,oak if j%2 else gold)
            for j in range(5):tier('fruit',.415,.086+j*.095,(j%2-.5)*.38,.181,.316,.35,palette[j])
        elif has('mug_pair','gravy'):
            for j in range(2 if has('mug_pair') else 1):
                x=0 if has('gravy') else (j-.5)*.405
                tier('porcelain',x,0,0,.392 if x else .704,1,.97,white if j==0 else red)
                box('opening',x,1,0,.239 if x else .419,.015,.59,oak)
                box('handle',x+(.235 if j else -.235),.501,0,.183,.402,.142,gold)
            if has('gravy'):
                box('spout',.36,.852,0,.287,.235,.313,white)
                for i in [-1,1]:box('holly',.077*i,.55,.492,.12,.148,.054,green)
        else:
            box('tray',0,.041,0,1,.082,1,oak)
            tier('bowl',-.187,.082,0,.537,.477,.764,green)
            box('surface',-.187,.557,0,.36,.012,.511,gold)
            if has('milk'):
                box('carton',.258,.484,0,.27,.82,.521,white)
                box('label',.258,.532,.26,.243,.273,.023,glass)
                box('cap',.258,.945,0,.131,.137,.496,red)
            else:
                for i in range(7):box('whisk',.261+(i-3)*.032,.43,0,.019,.61,.186,gold)
                box('grip',.261,.842,0,.137,.343,.183,oak)
    elif has('8ball','rim_nardi','curved_corner'):
        if has('curved_corner'):
            for i in range(15):
                a=pi*i/28
                for y,r,t,c in [(.451,.16,.902,oak),(.95,.264,.1,steel)]:
                    box('counter',cos(a),y,sin(a),r,t,r,c)
        else:
            steps=10 if has("8ball") else 24
            for i in range(steps):
                a=i*2*pi/steps
                if has('8ball'):box('loop',.119*cos(a),.926+.091*sin(a),0,.075,.058,.053,gold)
                else:box('rim',0,.5+.45*cos(a),.45*sin(a),.485,.132,.132,oak)
            if has('8ball'):
                tier('ball',0,0,0,1,.852,1,rubber)
                box('label',0,.45,.495,.36,.297,.041,white)
                for y in [.393,.51]:box('eight',0,y,.523,.126,.108,.035,rubber)
            else:
                box('hub',0,.5,0,1,.23,.23,steel)
                box('cross',0,.5,0,.37,.091,.905,steel)
                box('spoke',0,.275,0,.37,.447,.097,steel)
    elif has('pinata'):
        pivot=[0,.753,0];axis=[0,0,1]
        box('cord',0,.859,0,.025,.282,.066,oak)
        for j in range(6):box('fringe',0,.346+j*.059,0,.761,.065,1,palette[j],True)
        for t in [-1,1]:
            for u in [-1,1]:box('leg',t*.276,.17,u*.28,.129,.34,.242,gold,True)
        box('head',.355,.691,0,.296,.31,.695,red,True)
        for t in [-1,1]:box('ear',.374,.901,t*.233,.087,.21,.136,glass,True)
    elif has('shield','elf_sign','neon_sign','candle_arch'):
        if has('candle_arch'):
            box('foot',0,.055,0,1,.11,1,oak)
            for i in range(13):
                a=pi*i/12
                box('arch',.46*cos(a),.115+.638*sin(a),0,.124,.181,.483,oak)
                if i%2==0:
                    box('candle',.46*cos(a),.276+.638*sin(a),0,.034,.219,.22,white)
                    box('flame',.46*cos(a),.418+.638*sin(a),0,.031,.079,.174,gold)
        elif has('shield'):
            for i in range(8):box('shield',0,.064+.125*i,0,min(1,.152+i*.148),.126,.74,red)
            box('cross',0,.559,.412,.084,.754,.26,gold)
            box('bar',0,.723,.412,.745,.066,.26,gold)
        elif has('elf'):
            box('upright',-.436,.5,0,.129,1,1,green)
            box('top',0,.924,0,1,.152,1,red)
            tier('face',-.205,.452,0,.352,.336,.84,white)
            for i in range(4):box('hat',-.205,.794+i*.052,0,.42-i*.096,.058,1,red)
            for i in [-1,1]:box('eye',-.205+.069*i,.637,.44,.038,.049,.149,rubber)
        else:
            box('back',0,.5,0,1,1,.43,rubber)
            box('rim',0,.83,.337,.661,.04,.23,'#ff4597')
            for i in range(10):
                for t in [-1,1]:box('glass',t*(.307-.032*i),.793-i*.039,.337,.043,.056,.246,'#ff4597')
            box('stem',0,.293,.337,.026,.339,.242,glass)
            box('foot',0,.123,.337,.337,.052,.242,glass)
    else:raise ValueError(k)
    parts=base+moving
    assert bool(moving)==bool(joint)
    lo=[min(s['at'][i]-s['size'][i]/2 for s in parts) for i in range(3)]
    hi=[max(s['at'][i]+s['size'][i]/2 for s in parts) for i in range(3)]
    scale=[m/(b-a) for m,a,b in zip([w,h,d],lo,hi)]
    def point(p):return [(v-a)*s-c for v,a,s,c in zip(p,lo,scale,[w/2,0,d/2])]
    for s in parts:
        s['at']=point(s['at'])
        s['size']=[v*t for v,t in zip(s['size'],scale)]
    bodies=[dict(id='Base',motion='fixed',density=700,solids=base)]
    if joint:
        spec=dict(parent='Base',anchor=dict(worldPivot=point(pivot),worldAxis=axis),damping=.35)
        if has('forklift'):spec.update(kind='prismatic',range=[0,h*.6])
        else:spec.update(kind='revolute',rangeDeg=[-32,32] if has('bike','moto','kart','pinata') else [0,90])
        bodies.append(dict(id=joint[0],motion='dynamic',density=600,joint=spec,solids=moving))
    assert [b['id'] for b in bodies[1:]]==joint
    return dict(name=k,bodies=bodies)
if __name__=='__main__':
    ids=set(Path(__file__).with_name('rebuild_ids.txt').read_text().splitlines())
    orders={r['id']:r for r in lines(CW/'docs/metropolis-work-orders/mega_wishlist_queue.jsonl')}
    def rows():
        for k in sorted(ids):
            doc=design(orders[k])
            yield dict(id=k,sha=hashlib.sha256(json.dumps(doc,sort_keys=True).encode()).hexdigest(),document=doc,approximations={'work_order_rebuild':1})
    save('rebuilds.jsonl',rows())

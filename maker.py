import functools, random
from tiny import DATA, tokens, grams, features, gzip, json, np, Path
from cabinet import cabinet, ball, tube, body, document, compile_glb, block
from collections import Counter
from swirls import poop

palette=dict(blue='#2664fb',red='#fa2637',orange='#ff811b',yellow='#ffbd18',pink='#ff69aa',green='#29ae75',purple='#894bef',white='#fff9ee',black='#252533',teal='#19b0ad')
ignore=set('make makke create build show give generate a me please the an with i want of and my two 2 doors rectangular that open up'.split())
@functools.cache
def library():
    with gzip.open(DATA) as f:
        paths=[json.loads(line)['asset'] for line in f]
    return [(p,set(tokens(Path(p).stem)),grams(tokens(Path(p).stem))) for p in paths]

def search(words):
    q=set(words)
    if not q: raise ValueError('Try an object name, like pickup truck.')
    g=grams(q)
    weights=np.load('ranker.npy')
    score,path=max((features(q,g,t,h)@weights,path) for path,t,h in library())
    if score< -1.3: raise ValueError('No close match. Try a shorter name or a suggestion.')
    return path

def load_doc(path):
    file=DATA.parent/'khr3'/Path(path).with_suffix('.json')
    if file.exists():return json.loads(file.read_text())
    with gzip.open(DATA) as f:
        for line in f:
            row=json.loads(line)
            if row['asset']==path:return row['document']
    raise ValueError('Asset missing')

def make(prompt):
    words=tokens(prompt)
    color=next((palette[w] for w in words if w in palette),None)
    q=[w for w in words if w not in palette and w not in ignore]
    if q in (['poop'], ['pile', 'poop']):
        return poop()
    if q in (['cabinet'],['cupboard'],['wardrobe']):
        return cabinet(color or '#ffad32')
    if len(q)==1 and q[0] in ('ball','sphere','balloon','baln','baloon','ballon'):
        c=color or palette['red']
        if q[0] in ('ball','sphere'):
            return document('Ball',body('Ball',ball(c,(0,1,0),1),motion='dynamic'))
        return document('Balloon',body('Balloon',ball(c,(0,2.3,0),.86),
            tube(c,(0,1.4,0),.095,.15,.032),tube('#987975',(0,.665,0),.009,1.33),motion='dynamic'))
    path=random.choice(library())[0] if prompt=='surprise' else search(q)
    doc=load_doc(path)
    if color:
        parts=[s for b in doc['bodies'] for s in b['solids'] if s.get('color')]
        colors=Counter(s['color'] for s in parts)
        def vivid(c):
            rgb=bytes.fromhex(c[1:7])
            return max(rgb)-min(rgb)>48
        if colors:
            paint={max(colors,key=lambda c:(vivid(c),colors[c]))}
            if 'veh_pickup' in path:
                paint={'#17a398','#1d63b8','#2a9d5c','#d62828','#f26419','#f7b801'}
            for s in parts:
                if s['color'] in paint:s['color']=color
    return doc

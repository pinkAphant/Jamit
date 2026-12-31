import functools
from tiny import DATA, tokens, grams, features, gzip, json, np, Path
from khr3 import compile_glb
from collections import Counter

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
    path=search(q)
    doc=load_doc(path)
    if color:
        parts=[s for b in doc['bodies'] for s in b['solids'] if s.get('color')]
        colors=Counter(s['color'] for s in parts)
        def vivid(c):
            rgb=bytes.fromhex(c[1:7])
            return max(rgb)-min(rgb)>48
        if colors:
            paint={max(colors,key=lambda c:(vivid(c),colors[c]))}
            for s in parts:
                if s['color'] in paint:s['color']=color
    return doc

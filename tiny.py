"""Learn a compact prompt-to-CAD retrieval score from CubicWave only."""
import gzip, json, random, re
from pathlib import Path
import numpy as np

DATA=Path('../CubicWave/khr3-documents.jsonl.gz')
def tokens(text):
    return re.findall('[a-z0-9]+',text.lower())

def grams(words):
    return {('$'+w+'$')[i:i+3] for w in words for i in range(len(w))}

def features(q,g,t,h):
    hits=len(q&t)
    overlap=len(g&h)
    return [1,hits/len(q),hits/len(t),overlap/max(len(g),1),overlap/max(len(h),1),float(q==t)]

def train(data=DATA):
    rng=random.Random(31)
    with gzip.open(data) as f:
        names=sorted({Path(json.loads(line)['asset']).stem for line in f})
    rng.shuffle(names)
    catalog=[(set(tokens(n)),grams(tokens(n))) for n in names]
    cut=int(.9*len(names))
    def example(i):
        words=tokens(names[i])
        if len(words)>2: words.pop(rng.randrange(len(words)))
        if rng.random()<.5:
            j=rng.randrange(len(words))
            w=words[j]
            if len(w)>3:
                k=rng.randrange(len(w))
                words[j]=w[:k]+w[k+1:]
        return set(words),grams(words)
    rows=[]
    for i in range(cut):
        q,g=example(i)
        candidates=rng.sample(range(cut),64)
        hard=max((j for j in candidates if j!=i),key=lambda j:len(g&catalog[j][1]))
        for j in (i,hard):
            rows.append(features(q,g,*catalog[j]))
    x=np.asarray(rows)
    y=np.arange(len(x))%2==0
    w=np.zeros(x.shape[1])
    for _ in range(450):
        w+=2*(x.T@(y-1/(1+np.exp(-x@w)))/len(y)-.001*w)
    w=w.astype('float32')
    np.save('ranker.npy',w)
    wins=0
    for i in range(cut,len(names)):
        q,g=example(i)
        scores=np.asarray([features(q,g,*item) for item in catalog])@w
        wins+=int(scores.argmax()==i)
    print(f'{cut} train IDs, {wins}/{len(names)-cut} held-out synthetic queries top-1, {w.nbytes} weight bytes')
    return w
if __name__=='__main__':
    train()

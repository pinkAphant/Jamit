"""Package a standalone Python CAD split. Group aliases by source and by geometry."""
from inventory import *
import gzip,zipfile,subprocess,sys
package=HOME.parent/'khr3/packages/python'
data=OUT/'kaggle'
data.mkdir(exist_ok=True)
def rows():
    with gzip.open(OUT/'editable.jsonl.gz','rt',encoding='utf8') as f:
        for line in f:yield json.loads(line)
groups={}
for r in rows():
    doc=r['document']
    geom=json.dumps(doc['bodies'],separators=(',',':'),sort_keys=True)
    groups[r['sha']]=hashlib.sha256(geom.encode()).hexdigest()
with (data/'train.jsonl').open('w',encoding='utf8') as train,(data/'valid.jsonl').open('w',encoding='utf8') as valid:
    for r in rows():
        group=groups[r['sha']]
        target='from khr3 import compile_glb\ndoc = '+repr(r['document'])+'\nglb = compile_glb(doc)'
        label=r['asset'][:-4].replace('_',' ')
        row=dict(split='valid' if int(group[:8],16)%10==0 else 'train',prompt='Model '+label+' as editable CAD.',target=target,photo=None,group=group,task='python',asset=r['asset'],kind=r['kind'])
        print(json.dumps(row,separators=(',',':')),file=valid if int(group[:8],16)%10==0 else train)
trainer=package/'src/khr3/train.py'
subprocess.run([sys.executable,str(trainer),'--check','--data',str(data)],check=True)
book=json.loads((package/'training/Kolmo-C12.ipynb').read_text())
book['cells'][0]['source']=['# Editable CAD catalog\nAttach only the extracted catalog dataset. Use a GPU and Internet. The 32-step pilot skips overlength examples and reports them.']
(OUT/'Catalog.ipynb').write_text(json.dumps(book,indent=2))
with zipfile.ZipFile(OUT/'catalog-kaggle.zip','w',8) as z:
    for name in ['train.jsonl','valid.jsonl']:z.write(data/name,name)
    z.write(trainer,'train_kolmo.py')
    z.write(OUT/'Catalog.ipynb','Catalog.ipynb')
with zipfile.ZipFile(OUT/'catalog-kaggle.zip') as z:
    assert z.testzip() is None
    print(sum(f.file_size for f in z.infolist()),(OUT/'catalog-kaggle.zip').stat().st_size)

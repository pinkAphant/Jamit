"""Bundle image and text supervision with one split per measured geometry."""
from inventory import *
import gzip,zipfile,sys,subprocess
root=OUT/'clean'
assets={r['id']:r for r in lines(root/'selected.jsonl')}
# Resolve before opening the output files. KHR3 main may lack vision_python.
from pilot_trainer import resolve_trainer
from check_pairs import check_pairs
trainer=resolve_trainer(OUT, HOME.parent/'khr3')
with gzip.open(OUT/'editable.jsonl.gz','rt',encoding='utf8') as f,(root/'train.jsonl').open('w') as train,(root/'valid.jsonl').open('w') as valid:
    for line in f:
        r=json.loads(line)
        k=r['asset'][:-4]
        if k not in assets:continue
        a=assets[k]
        split='valid' if a['valid'] else 'train'
        target='from khr3 import compile_glb\ndoc = '+repr(r['document'])+'\nglb = compile_glb(doc)'
        for j in [-1,0,1]:
            photo=None
            prompt='Model '+k.replace('_',' ')+' as editable CAD.'
            if j>=0:
                photo='views/'+a['glb'][:-4]+f'-{j}.jpg'
                path=root/photo
                path.parent.mkdir(exist_ok=True)
                if not path.exists():path.hardlink_to(OUT/'audit'/path.name)
                prompt='Reconstruct this object as editable CAD.'
            row=dict(split=split,group=a['group'],task='vision_python' if photo else 'python',prompt=prompt,photo=photo,target=target)
            print(json.dumps(row,separators=(',',':')),file=valid if a['valid'] else train)
print(check_pairs(root))
subprocess.run([sys.executable,str(trainer),'--check','--data',str(root)],check=True)
book=json.loads((OUT/'Catalog.ipynb').read_text())
book['cells'][0]['source']=['# Image and text to KHR3 Python\nAttach only the extracted clean-kaggle dataset. Enable GPU and Internet. Default 32 steps. Inspect overlength skips before scaling up.']
(root/'ImageCAD.ipynb').write_text(json.dumps(book,indent=2))
with zipfile.ZipFile(root/'clean-kaggle.zip','w',8) as z:
    for name in ['train.jsonl','valid.jsonl','ImageCAD.ipynb','summary.json']:z.write(root/name,name)
    z.write(trainer,'train_kolmo.py')
    for a in assets.values():
        for j in range(2):
            name='views/'+a['glb'][:-4]+f'-{j}.jpg'
            z.write(root/name,name)
with zipfile.ZipFile(root/'clean-kaggle.zip') as z:
    assert z.testzip() is None
    print(len(z.namelist()),sum(r.file_size for r in z.infolist()),(root/'clean-kaggle.zip').stat().st_size)

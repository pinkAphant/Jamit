"""Jamit local and notebook UI. Generated code is always treated as data."""
import ast, copy, json, os, re
from pathlib import Path
from jamit_exports import new_export, EXPORTS
from functools import lru_cache
import numpy as np
from tiny import tokens, grams, features
from khr3 import compile_glb, read_glb
from jamit_vision import caption
HERE=Path(__file__).resolve().parent
DATA=Path(os.environ.get('JAMIT_DATA',HERE.parent/'AI/khr3-conversion/train.jsonl'))
@lru_cache
def library():
    assets=[]
    catalog=HERE/'exports/catalog'
    if 'JAMIT_DATA' not in os.environ and (catalog/'index.jsonl').exists():
        with (catalog/'index.jsonl').open(encoding='utf8') as f:
            for line in f:
                row=json.loads(line)
                if row['kind'] not in ('cad','rebuild'):continue
                words=set(tokens(row['id']))
                if words:assets.append((row,words,grams(words)))
    if not DATA.exists() and assets:return assets,np.load(HERE/'ranker.npy')
    with DATA.open(encoding='utf8') as f:
        for line in f:
            row=json.loads(line)
            words=set(tokens(row['id']))
            if words: assets.append((row,words,grams(words)))
    return assets,np.load(HERE/'ranker.npy')

def parse_cad(source):
    """Read the training wrapper as data or use Jamit's bounded constructor language."""
    from cad_source import interpret
    if len(source.encode('utf8')) > 500000:
        raise ValueError("Document exceeds 500 KB")
    statements = ast.parse(source).body
    if len(statements) == 3 and isinstance(statements[0], ast.ImportFrom):
        template = ast.parse("from khr3 import compile_glb\ndoc = {}\nglb = compile_glb(doc)").body
        assignment = statements[1]
        if (ast.dump(statements[0]) == ast.dump(template[0])
                and ast.dump(statements[2]) == ast.dump(template[2])
                and isinstance(assignment, ast.Assign)
                and len(assignment.targets) == 1
                and isinstance(assignment.targets[0], ast.Name)
                and assignment.targets[0].id == 'doc'):
            doc = ast.literal_eval(assignment.value)
        else:
            raise ValueError("Expected the KHR3 training wrapper")
    elif (len(statements) == 1 and isinstance(statements[0], ast.Assign)
          and len(statements[0].targets) == 1 and isinstance(statements[0].targets[0], ast.Name)
          and statements[0].targets[0].id == 'cad' and isinstance(statements[0].value, ast.Dict)):
        doc = ast.literal_eval(statements[0].value)
    else:
        doc = interpret(source)
    if not isinstance(doc, dict):
        raise ValueError("Expected cad = document(...), cad = {...}, or a KHR3 training example")
    return json.loads(json.dumps(doc, allow_nan=False))


def export(source):
    doc = parse_cad(source)
    source = 'cad = ' + repr(doc)
    data=compile_glb(doc)
    if read_glb(data)['document']!=doc:raise ValueError("Round trip failed")
    root=new_export('jamit')
    model=root/'jamit.glb';model.write_bytes(data)
    script=root/'jamit.py'
    script.write_text("from pathlib import Path\nfrom khr3 import compile_glb\n"+source+"\nPath('jamit.glb').write_bytes(compile_glb(cad))\n",encoding='utf8')
    return str(model),str(model),str(script)

def make(prompt,image,variant=1):
    from kolmo_match import CLEAN,cad_match
    visual=image and (CLEAN/'retrieval.pt').exists()
    desc=caption(image) if image and not visual else ''
    colors={'red':'#cb4335','blue':'#226ee5','yellow':'#efbc28','green':'#218760','black':'#242328','white':'#eeeeeb'}
    if visual:
        row=cad_match(image,variant)
    else:
        query=set(tokens(prompt))-set('a an the of with make please me build create show in for this'.split())-colors.keys()
        if not query:query=set(tokens(desc))
        if not query:raise ValueError('Describe an object or add a photo')
        g=grams(query)
        rows,w=library()
        best=sorted(rows,key=lambda r:features(query,g,r[1],r[2])@w,reverse=True)
        row=best[int(variant)-1][0]
    if 'document' in row:
        doc=copy.deepcopy(row['document'])
    else:
        data=(HERE/'exports/catalog/glb'/row['glb']).read_bytes()
        doc=read_glb(data)['document']
    color=next((colors[t] for t in tokens(prompt) if t in colors),None)
    if color:
        for b in doc['bodies']:
            for s in b['solids']:
                if s.get('color'):s['color']=color
    import pprint
    code='cad = '+pprint.pformat(doc,width=100,sort_dicts=False)
    return (*export(code),code,('Vision · '+desc+'  \n' if desc else '')+('Rendered-view match · ' if visual else 'Catalog match · ')+row['id']+' · '+str(len(doc['bodies']))+' bodies')

def reconstruct(photo, extent):
    from box_cad import generate
    import pprint
    doc = generate(photo, extent)
    code = 'cad = ' + pprint.pformat(doc, width=100, sort_dicts=False)
    count = len(doc['bodies'][0]['solids'])
    return (*export(code), code, f'Predicted {count} boxes · longest side {extent:g} m')


def app():
    import gradio as gr
    with gr.Blocks(title='Jamit') as demo:
        gr.Markdown('# Jamit')
        from kolmo_match import matches,select_match
        with gr.Tab('Kolmo drawings'):
            with gr.Row():
                with gr.Column():
                    ref=gr.Image(type='filepath',label='Reference',height=240)
                    find=gr.Button('Find five drawings',variant='primary')
                    gallery=gr.Gallery(columns=5,rows=1,height=160,object_fit='contain',allow_preview=False,label='Choose a drawing')
                with gr.Column():
                    orbit=gr.Model3D(label='Selected drawing',height=360)
                    recipe=gr.File(label='Drop this recipe into Kolmo CAD Studio')
                    asset=gr.File(label='Assembly GLB')
            def lookup(photo):
                cards=matches(photo)
                return cards,*select_match(cards[0][1])
            def pick(evt: gr.SelectData):
                return select_match(evt.value['caption'])
            find.click(lookup,ref,[gallery,orbit,recipe,asset])
            gallery.select(pick,None,[orbit,recipe,asset])
        with gr.Tab('CubicWave Python'):
            with gr.Row():
                with gr.Column(scale=2):
                    image=gr.Image(type='filepath',label='Reference image (selects shape, text sets color)',height=220,sources=['upload','clipboard'])
                    prompt=gr.Textbox(label='Object or color edit',placeholder='Blue bar stool')
                    variant=gr.Slider(1,5,step=1,value=1,label='Catalog match')
                    go=gr.Button('Build from library',variant='primary')
                    if (HERE/'exports/catalog/box-pilot/box.pt').exists():
                        gr.Markdown('### Predict editable boxes · experimental\nBest with a centered, three-quarter render on a light background. Static shapes only.')
                        extent=gr.Number(value=1.0,label='Longest side in meters',minimum=.01,maximum=100)
                        predict=gr.Button('Generate geometry from image')
                    else:
                        predict=None
                    status=gr.Textbox(label='Source',interactive=False)
                with gr.Column(scale=3):
                    preview=gr.Model3D(label='Orbit preview',height=420)
                    with gr.Row():
                        glb=gr.File(label='GLB')
                        py=gr.File(label='Python')
            code=gr.Code(language='python',label='Edit KHR3 Python or CAD dictionary',lines=12)
            rebuild=gr.Button('Rebuild edits')
            go.click(make,[prompt,image,variant],[preview,glb,py,code,status])
            if predict is not None:
                predict.click(reconstruct,[image,extent],[preview,glb,py,code,status])
            rebuild.click(export,code,[preview,glb,py])
    return demo
if __name__=='__main__':app().launch(server_name='127.0.0.1',share=False,allowed_paths=[str(EXPORTS),str(HERE.parent/'AI/kolmo-lab/views')])

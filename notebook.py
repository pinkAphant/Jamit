"""Build the Kaggle notebook with an inline copy of the Jamit viewer."""
import base64,json
from pathlib import Path
def encoded(path):
    return base64.b64encode(Path(path).read_bytes()).decode()
cells=[]
def add(s,kind='code'):
    cell=dict(cell_type=kind,metadata={},source=s.splitlines(True))
    if kind=='code':cell.update(outputs=[],execution_count=None)
    cells.append(cell)
add("""# Jamit · Tiny CAD retrieval
Attach **khr3-documents.jsonl.gz** as private Kaggle input and enable internet for the package install. CPU is enough. The six coefficients learn how to rank existing CAD by name. Synthetic typo tests use disjoint asset IDs. Colors and basic shapes are handled by Python. No assets are uploaded by this notebook.""",'markdown')
add('%pip install -q "khr3[node]==0.43.0" numpy')
for file in ['tiny.py','cabinet.py','swirls.py','maker.py']:
    add('%%writefile '+file+'\n'+Path(file).read_text())
add("""from pathlib import Path
import tiny, maker
paths = list(Path('/kaggle/input').rglob('khr3-documents.jsonl.gz'))
if not paths:
    paths = [tiny.DATA]
maker.DATA = paths[0]
assert maker.DATA.exists(), 'Attach the converted CubicWave archive as input'
weights = tiny.train(maker.DATA)
print(weights)""")
add("""# Prepare an offline 3D preview
import base64, html
from IPython.display import HTML, display
template = base64.b64decode('"""+base64.b64encode(Path('index.html').read_bytes()).decode()+"""').decode()
script = base64.b64decode('"""+encoded('bundle.js')+"""').decode()
def preview(data):
    url = 'data:model/gltf-binary;base64,'+base64.b64encode(data).decode()
    page = template.replace('@font-face{font-family:DM;src:url(/font)}','')
    page = page.replace('</style>', 'form,nav,#random,#pile,#modelBar{display:none}</style>')
    page = page.replace('<script src="/bundle.js"></script>', '<script>window.embeddedGLB="'+url+'";</script><script>'+script+'</script>')
    display(HTML('<iframe width="100%" height="640" sandbox="allow-scripts allow-downloads" srcdoc="'+html.escape(page,quote=True)+'"></iframe>'))""")
add("""prompt = 'make a blue pickup truck'  # Try 'cabinet' or 'makke me red baln'
doc = maker.make(prompt)
data = maker.compile_glb(doc)
out = Path('jamit.glb')
out.write_bytes(data)
print(doc['name'], len(data), 'bytes', out.resolve())
preview(data)""")
Path('Jamit.ipynb').write_text(json.dumps(dict(nbformat=4,nbformat_minor=4,metadata=dict(kernelspec=dict(name='python3',display_name='Python 3',language='python')),cells=cells)))

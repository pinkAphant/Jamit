from pathlib import Path
from huggingface_hub import HfApi
import shutil,hashlib,json
root=Path(__file__).resolve().parent
stage=root/'hf-stage'
stage.mkdir(exist_ok=True)
for name in ['train.python.jsonl','valid.python.jsonl','sand3d.python.jsonl','checks.json','sand3d.errors.jsonl']:
 shutil.copyfile(root/name,stage/name)
(stage/'README.md').write_text("""---
language: en
task_categories:
- text-generation
configs:
- config_name: default
  data_files:
  - split: train
    path: train.python.jsonl
  - split: validation
    path: valid.python.jsonl
- config_name: sand3d
  data_files:
  - split: train
    path: sand3d.python.jsonl
---
# KHR3 Python CAD
The default configuration contains 3,319 training and 431 validation examples using khr3 0.43.0. Each row has an id and chat messages. The Python assistant response defines a CAD dictionary in meters and calls compile_glb. The separate Sand3D configuration reuses 2,703 base IDs from the default configuration. Keep it separate to avoid evaluation leakage. The source cache was already filtered. Two additional invalid outlines were excluded.
All accepted documents compiled and survived embedded GLB document comparison. Original visual fidelity and physics equivalence were not evaluated. Review generated Python before execution. No license grant is implied.
""",encoding="utf8")
api=HfApi()
user=api.whoami()['name']
if user.lower()!='pifreak':raise RuntimeError('Expected pifreak account')
repo=user+'/khr3-python-cad-043'
info=api.create_repo(repo,repo_type='dataset',private=True,exist_ok=True)
if not api.dataset_info(repo).private:raise RuntimeError('Expected a private dataset')
files=['train.python.jsonl','valid.python.jsonl','sand3d.python.jsonl','checks.json','sand3d.errors.jsonl','README.md']
print(api.upload_folder(repo_id=repo,repo_type='dataset',folder_path=stage,allow_patterns=files,commit_message='Add KHR3 Python CAD and separate Sand3D examples'))
for name in files:
 remote=api.hf_hub_download(repo_id=repo,repo_type='dataset',filename=name)
 assert Path(remote).read_bytes()==(stage/name).read_bytes(),name
print('Verified',repo)

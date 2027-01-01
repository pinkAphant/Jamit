"""Publish only verified C12 artifacts to the requested private HF account."""
import argparse
import hashlib
import json
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]/'exports/catalog'
RUN = ROOT/'local-q35/c12-20270101-011115'
DS = 'pifreak/jamit-c12-16k'
MODEL = 'pifreak/jamit-c12-qwen35-2b-675'


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def stage(tmp):
    data, model = tmp/'dataset',tmp/'model'
    data.mkdir()
    model.mkdir()
    for f in ('train.jsonl','valid.jsonl','README.md','summary.json','skins.csv','lengths.csv'):
        copyfile(ROOT/'c12-parts'/f,data/f)
    # A path can mix string keys and integer indices. Arrow lists require
    # homogeneous values, so use a reversible JSON string for Hub metadata.
    import zipfile
    with zipfile.ZipFile(data/'original.zip','w',zipfile.ZIP_DEFLATED) as archive:
        for item in sorted(data.iterdir()):
            if item.suffix!='.zip':
                archive.write(item,item.name)
    with (data/'README.md').open('a',encoding='utf8') as card:
        card.write('\nHub rows encode mixed key/index paths as path_json. Decode with json.loads before reassembly. Original local files are in original.zip.\n')
    groups = set()
    for split,n in [('train',2700),('valid',315)]:
        rows = list(map(json.loads,(data/(split+'.jsonl')).read_text(encoding='utf8').splitlines()))
        ids = {r['group'] for r in rows}
        if len(rows)!=n or groups & ids or max(r['tokens'] for r in rows)>16384:
            raise ValueError(split)
        groups.update(ids)
        with (data/(split+'.jsonl')).open('w',encoding='utf8') as out:
            for row in rows:
                path = row.pop('path',None)
                row['path_json'] = json.dumps(path)
                row.setdefault('body',None)
                row.setdefault('start',None)
                print(json.dumps(row,ensure_ascii=False),file=out)
    src = RUN/'kolmo-adapter'
    for f in ('adapter_model.safetensors','adapter_config.json','chat_template.jinja','tokenizer.json','tokenizer_config.json','preprocessor_config.json','video_preprocessor_config.json'):
        copyfile(src/f,model/f)
    report = Path(__file__).parent/'results/c12-675.json'
    if digest(model/'adapter_model.safetensors')!=json.loads(report.read_text())['adapter_sha256']:
        raise ValueError('Weights differ from the evaluation receipt')
    copyfile(report,model/'evaluation.json')
    (model/'README.md').write_text("""---
base_model: Qwen/Qwen3.5-2B
library_name: peft
datasets:
- pifreak/jamit-c12-16k
---
# Jamit C12 16K

LoRA adapter for KHR3 CAD JSON, trained for 675 updates on 2,700 text examples.
The base model is separate. Disable thinking and use the dataset chat format.
54 of 74 held-out joint reconstructions were exact given the moving geometry and joint type.
Three complete asset attempts exhausted the generation budget with incomplete JSON.
Validate output before use. See evaluation.json for the held-out results.
""",encoding='utf8')
    jobs = [('dataset',DS,data),('model',MODEL,model)]
    follow = ROOT/'local-q35/c12-20270101-030451/kolmo-adapter'
    if follow.is_dir():
        short = tmp/'short'
        short.mkdir()
        for f in model.iterdir():
            if f.name not in ('evaluation.json','README.md'):
                copyfile(follow/f.name,short/f.name)
        if digest(short/'adapter_model.safetensors')!='4f74cd08c2a7a24cdcef245d76d2b18ef81561645a3c2419868427211f362a06':
            raise ValueError('Unexpected short adapter')
        copyfile(Path(__file__).parent/'results/c12-short.json',short/'evaluation.json')
        card=(model/'README.md').read_text(encoding='utf8').split('# Jamit')[0]
        (short/'README.md').write_text(card+'''# Jamit C12 short document continuation

Continued from pifreak/jamit-c12-qwen35-2b-675 for 32 updates on 128 short complete documents.
Use this adapter directly on Qwen/Qwen3.5-2B. The parent is not required.
Two of three development prompts compiled without solid caps. Neither matched all dimensions.
One hinge matched and the second was absent. See evaluation.json.
''',encoding='utf8')
        jobs.append(('model','pifreak/jamit-c12-qwen35-2b-short32',short))
    return jobs


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--check',action='store_true')
    args=p.parse_args()
    with TemporaryDirectory(dir=ROOT) as tmp:
        jobs=stage(Path(tmp))
        for kind,repo,folder in jobs:
            print(repo,sum(f.stat().st_size for f in folder.iterdir()),'bytes staged',flush=True)
        if args.check:
            return
        from huggingface_hub import HfApi
        api=HfApi(endpoint='https://huggingface.co',token=True)
        if api.whoami()['name'].lower()!='pifreak':
            raise RuntimeError('Expected pifreak')
        for kind,repo,folder in jobs:
            api.create_repo(repo_id=repo,repo_type=kind,private=True,exist_ok=True)
            info=api.repo_info(repo_id=repo,repo_type=kind)
            if not info.private:
                raise RuntimeError('Existing repository is public, stopping before upload')
            files=list(folder.iterdir())
            api.upload_folder(repo_id=repo,repo_type=kind,folder_path=folder,
                              allow_patterns=[f.name for f in files],commit_message='Publish Jamit C12 16K run 675')
            head=api.repo_info(repo_id=repo,repo_type=kind)
            if not head.private:
                raise RuntimeError('Unexpected visibility')
            for f in files:
                remote=api.hf_hub_download(repo_id=repo,repo_type=kind,filename=f.name,
                                            revision=head.sha,force_download=True)
                if digest(f)!=digest(Path(remote)):
                    raise ValueError(f.name)
            print('Verified private',repo,head.sha,flush=True)


if __name__=='__main__':
    main()

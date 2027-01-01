"""Build split-preserving C12 chat tasks. No assistant program is executed."""
import ast
from collections import Counter
from pathlib import Path
import json
import re

ROOT = Path(__file__).resolve().parents[1]/'exports/catalog'
DATA = ROOT/'clean'


def compact(obj):
    return json.dumps(obj, separators=(',', ':'), ensure_ascii=False, allow_nan=False)


def target_doc(source):
    tree = ast.parse(source)
    assign, = [s for s in tree.body if isinstance(s, ast.Assign)
               and any(isinstance(t, ast.Name) and t.id == 'doc' for t in s.targets)]
    return ast.literal_eval(assign.value)


def tasks(doc, prompt, length, limit=16384):
    """Recursively bisect large JSON nodes. Every part retains a typed address."""
    def fragment(node, path, start=None):
        is_list = isinstance(node, list)
        location = compact(path)
        if start is not None:
            location += f' indices {start} through {start+len(node)-1}'
        brief = prompt + ' Return KHR3 CAD JSON at path ' + location + ' using SI meters.'
        if is_list and node and isinstance(node[0], dict):
            labels = [str(x.get('name',x.get('id',''))) for x in node if isinstance(x,dict)]
            if any(labels):
                brief += ' In order: ' + ', '.join(labels)
        if start is not None and isinstance(node,dict):
            brief += ' Keys in order: ' + ', '.join(node)
        text = compact(node)
        system = 'Output only the requested JSON value. Preserve dimensions, materials and joint frames.'
        tokens = length(system,brief,text)
        if tokens <= limit:
            yield dict(path=path,start=start,task='part' if path else 'whole',tokens=tokens,
                       messages=chat(system,brief,text))
        elif is_list and len(node)>1:
            mid = len(node)//2
            yield from fragment(node[:mid],path,start or 0)
            yield from fragment(node[mid:],path,(start or 0)+mid)
        elif isinstance(node,dict) and (len(node)>8 or (start is not None and len(node)>1)):
            mid = len(node)//2
            items = list(node.items())
            yield from fragment(dict(items[:mid]),path,start or 0)
            yield from fragment(dict(items[mid:]),path,(start or 0)+mid)
        elif isinstance(node,dict):
            for key,value in node.items():
                yield from fragment(value,path+[key])
        elif is_list and node:
            yield from fragment(node[0],path+[start or 0])
        else:
            raise ValueError('Cannot divide '+location)
    yield from fragment(doc,[])


def chat(system,brief,text):
    return [dict(role=r,content=v) for r,v in zip(('system','user','assistant'),(system,brief,text))]


def reconstruct(rows):
    # Build the tree using only paths, offsets and answers. No original skeleton.
    root = {}
    for r in rows:
        value = json.loads(r['messages'][2]['content'])
        path = r['path']
        if not path:
            if len(rows)!=1:
                raise ValueError('Multiple roots')
            return value
        node = root
        for i,key in enumerate(path):
            last = i == len(path)-1
            if last and isinstance(value,dict) and r['start'] is not None:
                child = {}
            elif last and r['start'] is None:
                child = value
            else:
                child = [] if last or isinstance(path[i+1],int) else {}
            if isinstance(node,list):
                if key == len(node):
                    node.append(child)
                elif last and r['start'] is None:
                    raise ValueError('Duplicate element')
            else:
                if key in node and last and r['start'] is None:
                    raise ValueError('Duplicate key')
                node.setdefault(key,child)
            node = node[key]
        if r['start'] is not None:
            if len(node)!=r['start']:
                raise ValueError('Missing or overlapping chunk')
            if isinstance(value,dict):
                if node.keys() & value.keys():
                    raise ValueError('Overlapping mapping')
                node.update(value)
            else:
                node.extend(value)
    return root


def joint_tasks(doc, prompt, length):
    meta = doc.get('extras',{}).get('pieceMeta',{}).get('scene_extras',{}).get('c12',{})
    for body in doc['bodies']:
        if not body.get('joint'):
            continue
        system = 'Return only the missing KHR3 body joint as JSON. Use SI meters and degrees.'
        brief = (prompt+' Restore the '+body['joint']['kind']+' joint on '+body['id']+
                 '. Bodies: '+compact([b['id'] for b in doc['bodies']])+
                 '. Piece: '+compact(meta)+'. Moving geometry: '+compact(body['solids']))
        answer = compact(body['joint'])
        n = length(system,brief,answer)
        if n <= 16384:
            yield dict(task='joint',body=body['id'],tokens=n,messages=chat(system,brief,answer))


def main():
    from pilot_trainer import resolve_trainer
    resolve_trainer(ROOT,ROOT.parents[2]/'khr3')
    from still_q35 import processor
    proc = processor()

    def length(*args):
        ids = proc.tokenizer.apply_chat_template(chat(*args),chat_template=proc.chat_template,
                    tokenize=True,enable_thinking=False,add_generation_prompt=False,return_dict=True)
        return len(ids['input_ids'])

    out = ROOT/'c12-parts'
    out.mkdir(exist_ok=True)
    groups = set()
    summary = {}
    for split in ['train','valid']:
        counts = Counter()
        with (DATA/(split+'.jsonl')).open(encoding='utf8') as src, (out/(split+'.tmp')).open('w',encoding='utf8') as dest:
            for line in src:
                row = json.loads(line)
                if row['task']!='python' or not re.search(r"['\"]name['\"]:\s*['\"]c12_",row['target']):
                    continue
                doc = target_doc(row['target'])
                if not doc['name'].startswith('c12_'):
                    continue
                if row['group'] in groups:
                    raise ValueError('Duplicate group or split leak')
                groups.add(row['group'])
                parts = list(tasks(doc,row['prompt'],length))
                if compact(reconstruct(parts)) != compact(doc):
                    raise ValueError('Reassembly failed '+doc['name'])
                counts['assets'] += 1
                if len(parts)>1:
                    counts['segmented_assets'] += 1
                for part in parts+list(joint_tasks(doc,row['prompt'],length)):
                    counts[part['task']] += 1
                    counts['tokens'] += part['tokens']
                    counts['max_length'] = max(counts['max_length'],part['tokens'])
                    print(compact(dict(group=row['group'],name=doc['name'],**part)),file=dest)
        if not counts['assets']:
            raise ValueError('Empty split')
        summary[split] = dict(counts)
        print(split,counts)
    (out/'README.md').write_text("""---
language: en
task_categories:
- text-generation
configs:
- config_name: default
  data_files:
  - split: train
    path: train.jsonl
  - split: validation
    path: valid.jsonl
---
# Jamit C12 document and joint tasks

Each chat requests a complete KHR3 JSON document, a named fragment or a missing joint.
Group on the original asset hash. Preserve the source train and validation splits.
Parts have a path and optional zero-based offset. Reconstruct them in file order using
conversion/c12_tasks.py. Joint answers are separate exercises and must be excluded
when reassembling. The source document can be recovered exactly for every group.
The token cap includes the full chat with thinking disabled under the Qwen3.5-2B template.
Lengths and skins CSVs refer to the original Python and image examples, not the compact tasks.
No images or executable Python are needed for the compact JSON tasks.
This is an internal derivative dataset. Review source rights before distribution.
""",encoding='utf8')
    for split in summary:
        (out/(split+'.tmp')).replace(out/(split+'.jsonl'))
    (out/'summary.json').write_text(json.dumps(summary,indent=2))


if __name__=='__main__':
    main()

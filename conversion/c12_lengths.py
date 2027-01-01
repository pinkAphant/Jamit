"""Measure exact Qwen input+answer lengths for each C12 asset and skin."""
from collections import Counter, defaultdict
import csv

from PIL import Image
from c12_tasks import ROOT, DATA, target_doc
from pilot_trainer import resolve_trainer


def main():
    resolve_trainer(ROOT, ROOT.parents[2]/'khr3')
    from still_q35 import trainer, processor
    proc = processor()
    out = ROOT/'c12-parts'
    out.mkdir(exist_ok=True)
    totals = defaultdict(Counter)
    groups = set()
    with (out/'lengths.csv').open('w', newline='', encoding='utf8') as f:
        writer = csv.writer(f)
        writer.writerow(['split','name','skin','task','group','tokens','photo'])
        for split in ('train','valid'):
            by_group = defaultdict(list)
            for r in trainer['load'](DATA, split):
                by_group[r['group']].append(r)
            for group, rows in by_group.items():
                text, = [r for r in rows if r['task']=='python']
                doc = target_doc(text['target'])
                if not doc['name'].startswith('c12_'):
                    continue
                if group in groups or any(x['target'] != text['target'] for x in rows):
                    raise ValueError(f'Cross-split or mismatched group {group}')
                groups.add(group)
                meta = doc.get('extras',{}).get('pieceMeta',{}).get('scene_extras',{}).get('c12',{})
                skin = meta.get('skin') or '(unassigned)'
                # Qwen image token counts depend on resolution, independent of pixel values.
                cache = {}
                for row in rows:
                    size = None
                    if row['photo']:
                        with Image.open(DATA/row['photo']) as im:
                            size = im.size
                    key = row['task'], size, row['prompt']
                    if key not in cache:
                        m = trainer['messages'](DATA,row)
                        m.append({'role':'assistant','content':[{'type':'text','text':row['target']}]})
                        cache[key] = trainer['apply_chat'](proc,m,False)['input_ids'].size(1)
                    n = cache[key]
                    writer.writerow([split,doc['name'],skin,row['task'],group,n,row['photo']])
                    for label in (skin,'(total)'):
                        c = totals[split,label]
                        c['assets'] += int(row['task']=='python')
                        c[row['task']] += n
                        c['all_tokens'] += n
                        c['over_16k_rows'] += int(n>16384)
                        c['max_tokens'] = max(c['max_tokens'],n)
    with (out/'skins.csv').open('w',newline='',encoding='utf8') as f:
        writer = csv.writer(f)
        fields = ['assets','python','vision_python','all_tokens','over_16k_rows','max_tokens']
        writer.writerow(['split','skin',*fields])
        for (split,skin), c in sorted(totals.items()):
            writer.writerow([split,skin,*[c[k] for k in fields]])
            if skin == '(total)':
                print(split,dict(c))


if __name__ == '__main__':
    main()

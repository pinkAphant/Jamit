"""Measure held-out answer likelihood before and after continuing a door adapter."""
import argparse
import json
import re
from pathlib import Path
from c12_tasks import target_doc


def doors(rows):
    for row in rows:
        if 'door' not in row['target']:
            continue
        doc = target_doc(row['target'])
        if re.search(r'(?:^|_)door(?:_|$)', doc['name']) and any(
            b.get('joint',{}).get('kind')=='revolute' for b in doc['bodies']
        ):
            yield row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run',type=Path)
    parser.add_argument('--wait-pid',type=int)
    args = parser.parse_args()
    if args.wait_pid:
        import psutil
        try:
            psutil.Process(args.wait_pid).wait()
        except psutil.NoSuchProcess:
            pass
    dest = args.run/'kolmo-adapter'
    report = json.loads((dest/'run.json').read_text())
    import torch
    from peft import PeftModel
    from long_q35 import DATA, trainer, load, encode, fused, revision
    if report['revision'] != revision:
        raise ValueError('Backbone revision changed')
    valid = list(doors(trainer['load'](DATA,'valid')))
    trained = {json.loads(line)['group'] for line in (args.run/'rows.jsonl').read_text().splitlines()}
    if not valid or trained.intersection(r['group'] for r in valid):
        raise ValueError('Invalid holdout')
    proc, base, _ = load(torch.bfloat16,{'':0})
    model = PeftModel.from_pretrained(base,report['parent'],adapter_name='initial')
    model.load_adapter(str(dest),adapter_name='continued')
    rows = []
    with torch.inference_mode(), fused():
        for r in valid:
            batch,n = encode(proc,r)
            inputs = {k:v.cuda() for k,v in batch.items()}
            y = inputs['input_ids'][0,n:]
            result = dict(group=r['group'],task=r['task'],photo=r['photo'],tokens=len(y))
            for adapter in ('initial','continued'):
                model.set_adapter(adapter)
                model.eval()
                states = base.model(**inputs,use_cache=False)[0][0,n-1:-1]
                total = 0.
                for i in range(0,len(y),128):
                    scores = base.lm_head(states[i:i+128]).float()
                    total += torch.nn.functional.cross_entropy(scores,y[i:i+128],reduction='sum').item()
                result[adapter] = total/len(y)
            rows.append(result)
            print(r['task'],r['group'][:8],result['initial'],result['continued'],flush=True)
    summary = {}
    for task in ('python','vision_python'):
        selected = [r for r in rows if r['task']==task]
        summary[task] = dict(rows=len(selected),
            improved=sum(r['continued']<r['initial'] for r in selected),
            **{k:sum(r[k] for r in selected)/len(selected) for k in ('initial','continued')})
    print(summary)
    (args.run/'holdout.json').write_text(json.dumps(dict(mean_nll=summary,rows=rows),indent=2))


if __name__=='__main__':
    main()

"""Replay the original 2K pilot sampler without executing Python targets or loading model weights."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import random
from c12_tasks import target_doc
from long_q35 import DATA, encode, trainer
from still_q35 import processor


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('run',type=Path)
    args = p.parse_args()
    receipt = json.loads((args.run/'kolmo-adapter/run.json').read_text())
    if 'overlength' not in receipt:
        p.error('Expected an original 2048-token pilot receipt')
    proc = processor()
    seen, skipped = Counter(), Counter()
    valid = set()
    # The original evaluator shares the overlength counter with training.
    for r in trainer['load'](DATA,'valid'):
        if r['task'] in valid:
            continue
        if encode(proc,r)[0]['input_ids'].size(1)>2048:
            skipped[r['task']] += 1
        else:
            valid.add(r['task'])
        if len(valid)==2:
            break
    rows = trainer['load'](DATA,'train')
    random.Random(97).shuffle(rows)
    out = args.run/'replay.csv'
    with out.with_suffix('.tmp').open('w',newline='',encoding='utf8') as f:
        writer = csv.writer(f)
        writer.writerow(['index','name','task','tokens','status','joints','group'])
        for i,r in enumerate(rows):
            state, n = 'unreached', ''
            if seen.total() < receipt['steps']*4:
                n = encode(proc,r)[0]['input_ids'].size(1)
                state = 'used' if n<=2048 else 'too_long'
                (seen if state=='used' else skipped)[r['task']] += 1
            doc = target_doc(r['target'])
            joints = [b['joint']['kind'] for b in doc['bodies'] if b.get('joint')]
            writer.writerow([i,doc['name'],r['task'],n,state,'+'.join(joints),r['group']])
    if seen!=receipt['examples'] or skipped!=receipt['overlength']:
        raise ValueError('Replay totals differ from the recorded run')
    out.with_suffix('.tmp').replace(out)
    print(out,seen,skipped)


if __name__=='__main__':
    main()

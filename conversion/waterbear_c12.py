"""Matched spelling and forwarding experiment on held-out door prompts."""
import argparse
from collections import defaultdict
import hashlib
import itertools
import json
from pathlib import Path
import statistics
import sys

from door_holdout import doors
from c12_tasks import DATA

SHIELD = Path(__file__).resolve().parents[2]/'Waterbear/extras/tanninos_shield'


def experiment(rows, system):
    sys.path.insert(0,str(SHIELD))
    from waterbear_proxy import shield_inbound_messages
    from two_channel_arc import SAP_2019_REGISTER_CONTEXT
    for row in doors(rows):
        if row['task'] != 'python':
            continue
        clean = row['prompt']
        noisy = clean.replace('Model ', 'M0del ', 1).replace('editable CAD','edtiable CAD')
        if clean == noisy:
            raise ValueError(clean)
        for wb,typo in itertools.product(range(3),(False,True)):
            prompt = noisy if typo else clean
            raw = [{'role':'system','content':system},{'role':'user','content':prompt}]
            msgs = shield_inbound_messages(raw).forwarded_messages if wb else raw
            if wb==1:
                msgs = [raw[0],msgs[1]]
            expected = system + ('\n\n'+SAP_2019_REGISTER_CONTEXT if wb==2 else '')
            if len(msgs)!=2 or msgs[0]['content']!=expected:
                raise ValueError('System context varies across matched inputs')
            expected_user = prompt.replace('M0del ','model ',1) if wb else prompt
            if msgs[1]['content']!=expected_user:
                raise ValueError('Unexpected change to the technical prompt')
            yield (row['group'],wb,typo),msgs,row['target']


def summarize(scores):
    groups = sorted({k[0] for k in scores})
    if not groups or len(scores)!=len(groups)*6:
        raise ValueError('Incomplete matched design')
    effects = defaultdict(list)
    for g in groups:
        for i,label in enumerate(('direct','repair','shield')):
            effects[label+'_typo'].append(scores[g,i,True]-scores[g,i,False])
        effects['repair_noisy'].append(scores[g,1,True]-scores[g,0,True])
        effects['context_noisy'].append(scores[g,2,True]-scores[g,1,True])
        effects['context_clean'].append(scores[g,2,False]-scores[g,1,False])
        effects['shield_noisy'].append(scores[g,2,True]-scores[g,0,True])
    return {k:dict(mean=statistics.mean(v),lower=sum(x<0 for x in v),designs=len(v),
                   minimum=min(v),maximum=max(v)) for k,v in effects.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run',type=Path)
    parser.add_argument('--check',action='store_true')
    args = parser.parse_args()
    from pilot_trainer import resolve_trainer
    import runpy
    t = runpy.run_path(str(resolve_trainer(DATA.parent,SHIELD.parents[2]/'khr3')))
    cases = list(experiment(t['load'](DATA,'valid'), t['TASKS']['python']))
    trained = {json.loads(x)['group'] for x in (args.run/'rows.jsonl').read_text().splitlines()}
    if not cases or trained.intersection(k[0] for k,_,_ in cases):
        raise ValueError('Invalid split')
    print(len(cases),'matched prompts, all technical spans preserved')
    if args.check:
        return
    import torch
    from peft import PeftModel
    from long_q35 import fused, load, revision
    proc,base,_ = load(torch.bfloat16,{'':0})
    model = PeftModel.from_pretrained(base,str(args.run/'kolmo-adapter'))
    model.eval()
    scores = {}
    targets = {}
    results = []
    with torch.inference_mode(),fused():
        for key,msgs,target in cases:
            m = [dict(role=x['role'],content=[dict(type='text',text=x['content'])]) for x in msgs]
            prefix = t['apply_chat'](proc,m,True)['input_ids']
            n = prefix.size(1)
            m.append(dict(role='assistant',content=[dict(type='text',text=target)]))
            b = t['apply_chat'](proc,m,False)
            if not torch.equal(prefix,b['input_ids'][:,:n]):
                raise ValueError('Prompt boundary')
            tokens = b['input_ids'][0,n:]
            if not torch.equal(targets.setdefault(key[0],tokens),tokens):
                raise ValueError('Different supervision across arms')
            states = base.model(**b.to('cuda'),use_cache=False)[0][0,n-1:-1]
            total = 0.
            for i in range(0,len(tokens),128):
                logits = base.lm_head(states[i:i+128]).float()
                total += torch.nn.functional.cross_entropy(logits,tokens[i:i+128].cuda(),reduction='sum').item()
            scores[key] = total/len(tokens)
            results.append(dict(group=key[0],mode=['direct','repair','shield'][key[1]],typo=key[2],
                                answer_tokens=len(tokens),nll=scores[key]))
            if len(results)%6==0:
                print(len(results),flush=True)
    summary = summarize(scores)
    print(summary)
    hashes = {p:hashlib.sha256((SHIELD/p).read_bytes()).hexdigest()
              for p in ['waterbear_proxy.py','two_channel_arc.py']}
    report = dict(revision=revision,shield_files=hashes,effects=summary,rows=results)
    (args.run/'waterbear.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    main()

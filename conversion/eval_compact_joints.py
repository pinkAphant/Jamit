"""Greedy generation on all held-out compact joint tasks, with exact JSON scoring."""
import argparse
import json
from pathlib import Path
from collections import Counter
from eval_compact import check_data


def unique(items):
    if len(dict(items)) != len(items):
        raise ValueError("Duplicate key")
    return dict(items)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    rows = [r for r in check_data(args.run) if r["task"]=="joint"]
    rows.sort(key=lambda r:r["tokens"])
    if not rows:
        raise ValueError("No held-out joints")
    import torch
    from peft import PeftModel
    from long_q35 import load, trainer
    proc,base,_=load(torch.bfloat16,{'':0})
    model=PeftModel.from_pretrained(base,str(args.run/'kolmo-adapter'))
    model.eval()
    pad=proc.tokenizer.pad_token_id
    counts=Counter()
    with torch.inference_mode(), (args.run/'joint-generations.jsonl').open('w',encoding='utf8') as out:
        for start in range(0,len(rows),8):
            group=rows[start:start+8]
            prompts=[]
            for row in group:
                m=[dict(role=x['role'],content=[dict(type='text',text=x['content'])])
                   for x in row['messages'][:2]]
                prompts.append(trainer['apply_chat'](proc,m,True)['input_ids'][0])
            lengths=torch.tensor([len(x) for x in prompts])
            batch=torch.nn.utils.rnn.pad_sequence(prompts,batch_first=True,padding_value=pad,padding_side='left')
            n=batch.size(1)
            mask=(torch.arange(n)[None,:] >= (n-lengths[:,None])).long()
            outputs=model.generate(input_ids=batch.cuda(),attention_mask=mask.cuda(),
                                   do_sample=False,max_new_tokens=192,pad_token_id=pad)
            for row,answer in zip(group,proc.tokenizer.batch_decode(outputs[:,n:],skip_special_tokens=True)):
                ref=json.loads(row['messages'][2]['content'])
                try:
                    doc=json.loads(answer,object_pairs_hook=unique)
                except ValueError:
                    doc=None
                good=isinstance(doc,dict)
                checks=dict(parsed=good,exact=good and doc==ref,
                            kind=good and doc.get('kind')==ref['kind'],
                            anchor=good and doc.get('anchor')==ref.get('anchor'))
                counts.update(checks)
                print(json.dumps(dict(name=row['name'],body=row['body'],output=answer,**checks)),file=out,flush=True)
            print(start+len(group),counts,flush=True)


if __name__=='__main__':
    main()

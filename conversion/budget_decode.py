"""Bound the number of generated solids at complete object boundaries."""
import argparse
from pathlib import Path
import json
from generate_compact import compile_answer


def boundary(text, door, leaf_limit=6):
    """Return a structural continuation only after a complete solid."""
    marker = '"solids":['
    if marker not in text:
        return None
    head, solids = text.rsplit(marker,1)
    decoder = json.JSONDecoder()
    names = []
    try:
        while True:
            obj, end = decoder.raw_decode(solids)
            if not isinstance(obj,dict) or 'kind' not in obj:
                return None
            names.append(obj.get("name"))
            if end == len(solids):
                break
            if solids[end] != ',':
                return None
            solids = solids[end+1:]
    except json.JSONDecodeError:
        return None
    count = len(names)
    if not door:
        return ']}]}'
    if marker not in head:
        if ('head' in names and count >= 3) or count >= 4:
            return ']},{"id":"door_hinge","motion":"dynamic","density":650,"solids":['
    elif count >= leaf_limit:
        return '],"joint":'
    return None


class Budget:
    def __init__(self, tokenizer, offset, doors):
        self.tok, self.offset, self.doors = tokenizer, offset, doors
        self.pending = [[] for _ in doors]
        self.events = [[] for _ in doors]

    def __call__(self, ids, scores):
        for i, token in enumerate(scores.argmax(-1).tolist()):
            if not self.pending[i]:
                piece = self.tok.decode([token])
                if '}' not in piece:
                    continue
                prefix = self.tok.decode(ids[i,self.offset:].tolist(),skip_special_tokens=True)
                for j,c in enumerate(piece):
                    if c!='}':
                        continue
                    suffix = boundary(prefix+piece[:j+1],self.doors[i])
                    if suffix:
                        self.pending[i] = self.tok.encode(piece[:j+1]+suffix,add_special_tokens=False)
                        self.events[i].append([len(prefix),suffix])
                        break
            if self.pending[i]:
                scores[i].fill_(float('-inf'))
                scores[i,self.pending[i].pop(0)] = 0
        return scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run",type=Path)
    parser.add_argument("out",type=Path)
    parser.add_argument('--free',action='store_true',help='Run greedy decoding without solid caps')
    args=parser.parse_args()
    import torch
    from peft import PeftModel
    from long_q35 import trainer,load
    proc,base,_=load(torch.bfloat16,{'':0})
    model=PeftModel.from_pretrained(base,str(args.run/'kolmo-adapter')).eval()
    briefs = {
        'rowhouse':'Model c12 ct bay rowhouse door 1000x2200 as editable CAD.',
        'plain-door':'Model c12 ct bay rowhouse door 1000x2200 as editable CAD. Use two jambs, a lintel and a plain solid door leaf with a revolute hinge. No bars.',
        'bleacher':'Model c12 bleacher triangle infill 3m as editable CAD.'}
    prompts=[]
    for brief in briefs.values():
        system='Output only the requested JSON value. Preserve dimensions, materials and joint frames.'
        user=brief+' Return KHR3 CAD JSON at path [] using SI meters.'
        messages=[dict(role=k,content=[dict(type='text',text=v)]) for k,v in [('system',system),('user',user)]]
        prompts.append(trainer['apply_chat'](proc,messages,True)['input_ids'][0])
    pad=proc.tokenizer.pad_token_id
    ids=torch.nn.utils.rnn.pad_sequence(prompts,batch_first=True,padding_value=pad,padding_side='left')
    n=ids.size(1)
    mask=(torch.arange(n)[None,:]>=n-torch.tensor([len(x) for x in prompts])[:,None]).long()
    controller=Budget(proc.tokenizer,n,[True,True,False])
    args.out.mkdir(parents=True,exist_ok=False)
    with torch.inference_mode():
        seq=model.generate(input_ids=ids.cuda(),attention_mask=mask.cuda(),do_sample=False,
                           logits_processor=[] if args.free else [controller],pad_token_id=pad,max_new_tokens=1800)
    results={}
    for i,(key,answer) in enumerate(zip(briefs,proc.tokenizer.batch_decode(seq[:,n:],skip_special_tokens=True))):
        out=args.out/key
        out.mkdir()
        (out/'raw.txt').write_text(answer,encoding='utf8')
        item=dict(events=controller.events[i],compiled=False,limited=not args.free)
        try:
            item.update(geometry=compile_answer(answer,out),compiled=True)
        except Exception as exc:
            item['error']=str(exc)[:300]
        print(key,item)
        results[key]=item
    (args.out/'results.json').write_text(json.dumps(results,indent=2))


if __name__=='__main__':
    main()

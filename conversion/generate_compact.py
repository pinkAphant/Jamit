"""Generate a complete C12 document, save raw output and verify the GLB round trip."""
import argparse
import json
from pathlib import Path
from eval_q35 import measure


def compile_answer(answer, out):
    def unique(pairs):
        obj = dict(pairs)
        if len(obj) != len(pairs):
            raise ValueError("Duplicate object field")
        return obj
    doc = json.loads(answer,object_pairs_hook=unique)
    if not isinstance(doc,dict) or not doc.get('bodies'):
        raise ValueError("Expected a whole CAD document")
    (out/'document.json').write_text(json.dumps(doc,indent=2,allow_nan=False),encoding='utf8')
    info = measure('cad = '+repr(doc),out/'asset.glb')
    from khr3 import read_glb
    if read_glb((out/'asset.glb').read_bytes())['document']!=doc:
        raise ValueError('Embedded CAD did not match')
    return info


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run',type=Path)
    parser.add_argument('brief')
    parser.add_argument('out',type=Path)
    parser.add_argument('--limit',type=int,default=4096)
    args = parser.parse_args()
    from long_q35 import load, trainer, revision
    from peft import PeftModel
    import torch
    dest=args.run/'kolmo-adapter'
    report=json.loads((dest/'run.json').read_text())
    if report['mode']!='c12' or report['revision']!=revision:
        raise ValueError('Requires a compact C12 run')
    proc,base,_=load(torch.bfloat16,{'':0})
    model=PeftModel.from_pretrained(base,str(dest))
    model.eval()
    system='Output only the requested JSON value. Preserve dimensions, materials and joint frames.'
    user=args.brief.strip()+' Return KHR3 CAD JSON at path [] using SI meters.'
    messages=[dict(role=k,content=[dict(type='text',text=v)]) for k,v in [('system',system),('user',user)]]
    inputs=trainer['apply_chat'](proc,messages,True).to('cuda')
    n=inputs['input_ids'].size(1)
    budget=min(args.limit,report['max_length']-n)
    if budget<1:
        parser.error('No generation budget left')
    args.out.mkdir(parents=True,exist_ok=False)
    with torch.inference_mode():
        tokens=model.generate(**inputs,do_sample=False,max_new_tokens=budget)[0,n:]
    answer=proc.tokenizer.decode(tokens,skip_special_tokens=True)
    (args.out/'raw.txt').write_text(answer,encoding='utf8')
    info=compile_answer(answer,args.out)
    info.update(prompt=args.brief,tokens=len(tokens))
    (args.out/'measurements.json').write_text(json.dumps(info,indent=2))
    print(info)


if __name__=='__main__':
    main()

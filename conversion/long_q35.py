"""One unpadded example at a time. Probe uses a synthetic suffix and saves no weights."""
import argparse
import ast
import re
from collections import Counter
from contextlib import contextmanager
import json
from pathlib import Path
import random
import time

import torch
from peft import get_peft_model
from torch.utils.checkpoint import checkpoint
from pilot_trainer import resolve_trainer
from chunk_loss import head_backward

ROOT = Path(__file__).resolve().parents[1] / 'exports/catalog'
resolve_trainer(ROOT, ROOT.parents[2] / 'khr3')
from still_q35 import load, trainer, revision

DATA = ROOT / 'clean'


def encode(proc, row):
    if 'messages' in row:
        messages = [{'role': m['role'], 'content': [{'type':'text','text':m['content']}]}
                    for m in row['messages'][:2]]
    else:
        messages = trainer['messages'](DATA, row)
    prefix = trainer['apply_chat'](proc, messages, True)['input_ids']
    messages.append({'role': 'assistant', 'content': [{'type': 'text', 'text': row['target']}]})
    batch = trainer['apply_chat'](proc, messages, False)
    n = prefix.size(1)
    if not torch.equal(prefix, batch['input_ids'][:, :n]) or n >= batch['input_ids'].size(1):
        raise ValueError('Invalid assistant boundary')
    if 'messages' in row and batch['input_ids'].size(1) != row['tokens']:
        raise ValueError('Compact task was built with a different chat template')
    return batch, n


def backward(model, batch, n, divisor):
    inputs = {k: v.cuda() for k, v in batch.items()}
    base = model.get_base_model()
    with torch.autograd.graph.save_on_cpu(pin_memory=True), torch.autocast('cuda', dtype=torch.bfloat16):
        states = base.model(**inputs, use_cache=False)[0]
    return head_backward(base.lm_head, states[0, n-1:-1], inputs['input_ids'][0, n:], divisor)


@contextmanager
def fused():
    # Windows SDPA with native GQA falls back to the quadratic math backend.
    # Let Transformers expand K/V heads and require a fused kernel instead.
    from unittest.mock import patch
    from torch.nn.attention import sdpa_kernel, SDPBackend
    # A recording mock would retain every layer's CUDA key/value tensors.
    with patch('transformers.integrations.sdpa_attention.use_gqa_in_sdpa', new=lambda *a, **kw: False), sdpa_kernel(
        [SDPBackend.EFFICIENT_ATTENTION, SDPBackend.FLASH_ATTENTION]
    ):
        yield


def compact_rows():
    folder = ROOT/'c12-parts'
    valid = {r['group'] for r in trainer['load'](DATA,'valid')}
    rows = trainer['load'](folder,'train')
    allowed = {r['group'] for r in trainer['load'](DATA,'train')}
    for row in rows:
        if row['group'] in valid or row['group'] not in allowed:
            raise ValueError('Unknown or held-out group')
        if [m['role'] for m in row['messages']] != ['system','user','assistant']:
            raise ValueError('Expected a three-message task')
        row.update(target=row['messages'][2]['content'],photo=None)
    return rows


def door_rows(rows):
    valid = {r['group'] for r in trainer['load'](DATA,'valid')}
    selected = []
    for r in rows:
        if 'door' not in r['target']:
            continue
        doc = ast.literal_eval(ast.parse(r['target']).body[1].value)
        if not re.search(r'(?:^|_)door(?:_|$)', doc['name']):
            continue
        if not any(b.get('joint',{}).get('kind') == 'revolute' for b in doc['bodies']):
            continue
        if r['group'] in valid:
            raise ValueError('Validation leak')
        selected.append(r)
    return selected


def short_documents(rows):
    """Prioritize complete door and bleacher assets, then mix in other families."""
    short = [r for r in rows if r['task']=='whole' and r['tokens']<=2200]
    rng = random.Random(97)
    rng.shuffle(short)
    def priority(r):
        return ('door_' in r['name'] or 'bleacher' in r['name'])
    chosen = [r for r in short if priority(r)][:64]
    other = [r for r in short if not priority(r)]
    chosen.extend(other[:128-len(chosen)])
    if len({r['group'] for r in chosen}) != 128:
        raise ValueError('Need 128 distinct short training documents')
    return chosen


def train_epoch(proc, model, params, selected, args):
    if not selected:
        raise ValueError('No training rows')
    random.Random(97).shuffle(selected)
    mode = 'c12' if args.c12_from else 'doors'
    run = ROOT/'local-q35'/time.strftime(mode+'-%Y%m%d-%H%M%S')
    run.mkdir()
    print('run',run,len(selected),'rows',len(set(r['group'] for r in selected)),'groups')
    opt = torch.optim.AdamW(params,lr=1e-5,foreach=False)
    # Put the largest inputs first while the allocator is still fresh.
    if args.c12_from:
        # Mix small and large tasks across updates, keeping the longest input first.
        longest = max(range(len(selected)),key=lambda i:selected[i]['tokens'])
        selected[0],selected[longest] = selected[longest],selected[0]
        if args.c12_steps:
            selected = selected[:4*args.c12_steps]
    else:
        selected.sort(key=lambda r: -len(r['target'])//4000)
    counts = Counter()
    steps = 0
    with fused(), (run/'rows.jsonl').open('w',encoding='utf8') as log:
        for i in range(0,len(selected),4):
            subset = selected[i:i+4]
            opt.zero_grad(set_to_none=True)
            losses = []
            records = []
            for r in subset:
                batch, n = encode(proc,r)
                length = batch['input_ids'].size(1)
                if length > args.max_length:
                    raise ValueError(f'Overlength {length} in {r["group"]}')
                if length > 7000:
                    import gc
                    gc.collect()
                    torch.cuda.empty_cache()
                print('row',i+len(records),length,'allocated',torch.cuda.memory_allocated()/2**20)
                loss = backward(model,batch,n,len(subset))
                losses.append(loss)
                records.append(dict(step=steps+1,group=r['group'],photo=r['photo'],
                                    task=r['task'],tokens=length,loss=loss))
                counts[r['task']] += 1
            norm = torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
            if not norm.item() or any(p.grad is None for p in params):
                raise ValueError('Missing adapter gradients')
            opt.step()
            steps += 1
            for record in records:
                print(json.dumps(record),file=log)
            log.flush()
            print('step',steps,'loss',sum(losses)/len(losses),'peak MiB',torch.cuda.max_memory_allocated()/2**20,flush=True)
            if steps%16 == 0:
                model.save_pretrained(run/f'step-{steps}')
    dest = run/'kolmo-adapter'
    model.save_pretrained(dest)
    proc.save_pretrained(dest)
    report = dict(mode=mode,short_documents=args.short_documents,parent=str((args.doors_from or args.c12_from).resolve()),revision=revision,steps=steps,examples=counts,
                  max_length=args.max_length,nf4=args.nf4,lr=1e-5,seed=97,peak_mib=torch.cuda.max_memory_allocated()/2**20)
    (dest/'run.json').write_text(json.dumps(report,indent=2))
    print('Completed',dest)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--max-length', type=int, default=16384)
    parser.add_argument('--doors-from',type=Path,help='Continue a local adapter on one epoch of hinged doors')
    parser.add_argument('--c12-from',type=Path,help='Train the separate compact JSON tasks')
    parser.add_argument('--c12-steps',type=int)
    parser.add_argument('--short-documents',action='store_true')
    parser.add_argument('--nf4',action='store_true')
    args = parser.parse_args()
    if args.short_documents and (not args.c12_from or args.c12_steps):
        parser.error('--short-documents requires --c12-from and runs 32 updates')
    if args.doors_from and args.c12_from:
        parser.error('Choose one training format')
    if args.c12_steps is not None and (args.c12_steps < 1 or not args.c12_from):
        parser.error('--c12-steps needs --c12-from and a positive step count')
    torch.cuda.set_per_process_memory_fraction(0.78)
    torch.manual_seed(97)
    if args.nf4:
        from still_q35 import processor, model_id, Qwen3_5ForConditionalGeneration
        from transformers import BitsAndBytesConfig
        proc, name = processor(), model_id
        config = BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type='nf4',
                                    bnb_4bit_compute_dtype=torch.bfloat16,
                                    bnb_4bit_use_double_quant=True,
                                    llm_int8_skip_modules=['visual','lm_head'])
        base = Qwen3_5ForConditionalGeneration.from_pretrained(
            name,revision=revision,dtype=torch.bfloat16,device_map={'':0},
            quantization_config=config,attn_implementation='sdpa',use_kernels=False)
    else:
        proc, base, name = load(torch.bfloat16, {'': 0})
    cfg = trainer['lora_config']()
    cfg.lora_dropout = 0.05
    if args.doors_from or args.c12_from:
        from peft import PeftModel
        model = PeftModel.from_pretrained(base,str((args.doors_from or args.c12_from).resolve()),is_trainable=True)
    else:
        model = get_peft_model(base, cfg)
    for layer in base.model.language_model.layers:
        original = layer.mlp.forward
        def blocked(x, forward=original):
            pieces = x.split(1024, dim=1)
            if torch.is_grad_enabled():
                return torch.cat([checkpoint(forward, t, use_reentrant=False) for t in pieces], dim=1)
            return torch.cat([forward(t) for t in pieces], dim=1)
        layer.mlp.forward = blocked
    model.enable_input_require_grads()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': True})
    model.train()
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=5e-5)
    if args.c12_from:
        selected = compact_rows()
        if args.short_documents:
            selected = short_documents(selected)
        return train_epoch(proc,model,params,selected,args)
    rows = trainer['load'](DATA, 'train')
    if args.doors_from:
        return train_epoch(proc,model,params,door_rows(rows),args)
    row = next(r for r in rows if r['task']=='vision_python' and
               'commercial_four_wing_revolving_door' in r['target'])
    batch, n = encode(proc, row)
    actual = batch['input_ids'].size(1)
    if actual > args.max_length:
        raise ValueError('Probe needs at least the real example length')
    for key in ('input_ids','attention_mask','mm_token_type_ids','token_type_ids'):
        if key in batch:
            batch[key] = torch.nn.functional.pad(batch[key], (0,args.max_length-actual),
                                                  value=1 if key=='attention_mask' else 0)
    print('Probe', actual, 'real tokens, stress length', args.max_length)
    torch.cuda.reset_peak_memory_stats()
    start = time.monotonic()
    with fused():
        loss = backward(model, batch, n, 1)
    norm = torch.nn.utils.clip_grad_norm_(params,1.0,error_if_nonfinite=True)
    assert norm.item()>0 and all(p.grad is not None for p in params)
    opt.step()
    torch.cuda.synchronize()
    report = dict(model=name,revision=revision,gpu=torch.cuda.get_device_name(),real_tokens=actual,
                  stress_tokens=args.max_length,loss=loss,grad_norm=norm.item(),seconds=time.monotonic()-start,
                  peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
                  peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20)
    print(report)
    (ROOT/'local-q35'/f'probe-{args.max_length}.json').write_text(json.dumps(report,indent=2))


if __name__ == '__main__':
    main()

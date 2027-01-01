"""Compare pinned Qwen and one LoRA on the same validation door and short asset."""
import argparse
import json
import os
from pathlib import Path
import sys

HOME = Path(__file__).resolve().parents[1]
KHR = HOME.parent / 'khr3'
ROOT = HOME / 'exports/catalog'
DATA = ROOT / 'clean'
sys.path[:0] = [str(HOME), str(KHR / 'packages/python/src'), str(HOME / 'training')]


def cases():
    rows = [json.loads(line) for line in (DATA / 'valid.jsonl').read_text(encoding='utf8').splitlines()]
    texts = [r for r in rows if r['task'] == 'python']
    door = next(r for r in texts if 'ct bay rowhouse door 1000x2200' in r['prompt'])
    small = next(r for r in texts if len(r['target']) < 1000 and r['group'] != texts[0]['group'])
    for label, row in [('small', small), ('door', door)]:
        photo = next(r for r in rows if r['group'] == row['group'] and r['task'] == 'vision_python')
        if photo['target'] != row['target']:
            raise ValueError('Mismatched reference pair')
        yield label, row, photo


def measure(source, path):
    from jamit_gradio import parse_cad
    from khr3 import _js, compile_glb, read_glb
    import numpy as np
    from views import triangles
    if not (KHR / 'node_modules/@khr3/cad/package.json').is_file():
        raise RuntimeError('Build the sibling KHR3 checkout first')
    _js.runtime_dir = lambda: KHR
    doc = parse_cad(source)
    data = compile_glb(doc)
    rebuilt = read_glb(data)['document']
    path.write_bytes(data)
    pts, _ = triangles(path)
    if not np.isfinite(pts).all():
        raise ValueError('Nonfinite geometry')
    return dict(size_mm=(np.ptp(pts, axis=(0, 1))*1000).round(3).tolist(),
                floor_mm=round(float(pts[:, :, 1].min()*1000), 3),
                joints={b['id']: b['joint'] for b in rebuilt['bodies'] if b.get('joint')},
                triangles=len(pts))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('--references-only', action='store_true')
    parser.add_argument('--wait-pid', type=int)
    parser.add_argument('--door-only',action='store_true')
    parser.add_argument('--adapter-only',action='store_true')
    parser.add_argument('--limit',type=int,default=2048)
    args = parser.parse_args()
    if args.limit < 1:
        parser.error('Expected a positive token budget')
    out = args.run / ('references' if args.references_only else 'paired-eval')
    if not args.references_only and (args.door_only or args.adapter_only or args.limit != 2048):
        subset = 'door' if args.door_only else 'both'
        variants = 'adapter' if args.adapter_only else 'paired'
        out = args.run / f'eval-{subset}-{variants}-{args.limit}'
    out.mkdir(exist_ok=True)
    refs = {}
    pairs = [item for item in cases() if not args.door_only or item[0]=='door']
    for label, row, photo in pairs:
        refs[label] = measure(row['target'], out / (label+'-reference.glb'))
        print(label, row['prompt'], refs[label]['size_mm'], flush=True)
    (out / 'references.json').write_text(json.dumps(refs, indent=2))
    if args.references_only:
        return
    if args.wait_pid:
        import psutil
        try:
            worker = psutil.Process(args.wait_pid)
            print('Waiting for training process', worker.pid, flush=True)
            worker.wait()
        except psutil.NoSuchProcess:
            pass
    adapter = args.run / 'kolmo-adapter'
    if not (adapter / 'run.json').exists():
        adapter = args.run / 'kolmo-checkpoint'
    if not (adapter / 'adapter_model.safetensors').is_file():
        raise RuntimeError('Missing adapter after training')
    os.environ.update(HF_HOME=str(HOME.parent/'AI/caches/huggingface'), HF_HUB_OFFLINE='1',
                      TRITON_CACHE_DIR=str(ROOT/'local-q35/triton-cache'), TRITON_HOME=str(ROOT/'local-q35'))
    from pilot_trainer import resolve_trainer
    resolve_trainer(ROOT, KHR)
    import torch
    from peft import PeftModel
    from still_q35 import load, trainer
    proc, model, _ = load(torch.bfloat16, {'': 0})
    results = []
    variants = ('adapter',) if args.adapter_only else ('base','adapter')
    for variant in variants:
        if variant == 'adapter':
            model = PeftModel.from_pretrained(model, str(adapter))
        model.eval()
        for label, text, photo in pairs:
            for row in (text, photo):
                name = '-'.join([variant, label, row['task']])
                messages = trainer['messages'](DATA, row)
                inputs = trainer['apply_chat'](proc, messages, True).to('cuda')
                with torch.inference_mode():
                    seq = model.generate(**inputs, max_new_tokens=args.limit, do_sample=False)
                tokens = seq[0, inputs['input_ids'].shape[1]:]
                source = proc.tokenizer.decode(tokens, skip_special_tokens=True)
                (out / (name+'.txt')).write_text(source, encoding='utf8')
                record = dict(name=name, group=row['group'], tokens=len(tokens), compiled=False, limit=args.limit)
                try:
                    got = measure(source, out / (name+'.glb'))
                    ref = refs[label]
                    record.update(compiled=True, geometry=got, joints_equal=got['joints']==ref['joints'],
                                  size_within_1pct=all(abs(x-y)<=max(1, .01*y)
                                      for x,y in zip(got['size_mm'], ref['size_mm'])))
                except Exception as error:
                    record['error'] = str(error)[:400]
                results.append(record)
                print(name, record['compiled'], len(tokens), flush=True)
                (out/'results.json').write_text(json.dumps(dict(adapter=adapter.name, rows=results), indent=2))


if __name__ == '__main__':
    main()

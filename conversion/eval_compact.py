"""Compare a completed compact C12 adapter with its parent, weighting designs equally."""
import argparse
import hashlib
import json
import math
import statistics
from collections import Counter, defaultdict
from pathlib import Path

from c12_tasks import ROOT


def rows(path):
    with path.open(encoding="utf8") as stream:
        for line in stream:
            yield json.loads(line)


def signature(r):
    return r["group"], r["task"], r["tokens"]


def check_data(run):
    folder = ROOT / "c12-parts"
    train = Counter(map(signature, rows(folder / "train.jsonl")))
    valid = list(rows(folder / "valid.jsonl"))
    if not train or not valid or {k[0] for k in train}.intersection(r["group"] for r in valid):
        raise ValueError("Empty split or overlapping asset groups")
    if run:
        actual = list(rows(run / "rows.jsonl"))
        if Counter(map(signature, actual)) != train:
            raise ValueError("Training log does not cover the full task multiset by asset, type and length")
        if any(r["step"] != 1+i//4 or not math.isfinite(r["loss"]) for i,r in enumerate(actual)):
            raise ValueError("Missing update or nonfinite loss")
    print("Train",train.total(),"rows",sum(k[2]*v for k,v in train.items()),"tokens")
    print("Validation",len(valid),"rows",len({r["group"] for r in valid}),"designs")
    return valid


def summarize(data):
    summary = {}
    for task in ["whole","part","joint","all"]:
        grouped = defaultdict(list)
        for row in data:
            if task=="all" or row["task"]==task:
                grouped[row["group"]].append(row)
        if not grouped:
            continue
        means = {k:[statistics.mean(r[k] for r in group) for group in grouped.values()]
                 for k in ("parent","trained")}
        summary[task] = dict(designs=len(grouped),
            improved=sum(b<a for a,b in zip(means["parent"],means["trained"])),
            **{k:statistics.mean(values) for k,values in means.items()})
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--wait-pid", type=int)
    args = parser.parse_args()
    if args.wait_pid:
        import psutil
        try:
            psutil.Process(args.wait_pid).wait()
        except psutil.NoSuchProcess:
            pass
    run = args.run
    dest = run / "kolmo-adapter"
    valid = check_data(None if args.check else run)
    if args.check:
        return
    receipt = json.loads((dest/"run.json").read_text())
    from long_q35 import encode, fused, load, revision
    from peft import PeftModel
    import torch
    if receipt["revision"]!=revision or receipt["mode"]!="c12":
        raise ValueError("Unexpected training run")
    proc, base, _ = load(torch.bfloat16, {"":0})
    model = PeftModel.from_pretrained(base,receipt["parent"],adapter_name="baseline")
    model.load_adapter(str(dest),adapter_name="continued")
    result = []
    with torch.inference_mode(), fused(), (run/"validation.jsonl").open("w") as stream:
        for row in valid:
            row["target"] = row["messages"][-1]["content"]
            batch,n = encode(proc,row)
            inputs = {k:v.cuda() for k,v in batch.items()}
            target = inputs["input_ids"][0,n:]
            item = dict(group=row["group"],task=row["task"],answer_tokens=len(target))
            for adapter,key in [("baseline","parent"),("continued","trained")]:
                model.set_adapter(adapter)
                model.eval()
                h = base.model(**inputs,use_cache=False)[0][0,n-1:-1]
                total = torch.zeros((),device=h.device,dtype=torch.float32)
                for start in range(0,len(target),128):
                    logits = base.lm_head(h[start:start+128])
                    total += torch.nn.functional.cross_entropy(
                        logits.float(),target[start:start+128],reduction="sum")
                item[key] = total.item()/len(target)
                del h, logits
            print(json.dumps(item,allow_nan=False),file=stream,flush=True)
            result.append(item)
            if len(result)%25==0:
                print("Scored",len(result),"/",len(valid))
    stats = dict(validation_rows=len(result),mean_answer_nll=summarize(result),
                 adapter_sha256=hashlib.sha256((dest/"adapter_model.safetensors").read_bytes()).hexdigest())
    (run/"validation.json").write_text(json.dumps(stats,indent=2))
    print(stats)


if __name__ == "__main__":
    main()

"""Matched C12 validation. Only two chat turns leave the reference split."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path

from fireworks_c12 import DATA, ROOT, SPLITS

OUT = ROOT / "paired-c12"
SHORT = ROOT / "local-q35/c12-20270101-030451/kolmo-adapter"
LIMIT = 16000


def lines(path):
    for line in path.read_bytes().splitlines():
        yield json.loads(line)


def cases():
    valid = DATA / "valid.jsonl"
    assert_hash(valid, SPLITS["valid"][1])
    groups = {r["group"] for r in lines(ROOT/"c12-parts/valid.jsonl") if r["task"] == "whole"}
    for run in ["c12-20270101-030451", "c12-20270101-011115", "doors-20270101-005623"]:
        if groups.intersection(r["group"] for r in lines(ROOT/"local-q35"/run/"rows.jsonl")):
            raise ValueError("Overlapping training group in " + run)
    with (ROOT/"local-q35/20261231-234943/replay.csv").open(encoding="utf8") as f:
        if groups.intersection(r["group"] for r in csv.DictReader(f) if r["status"] == "used"):
            raise ValueError("Overlap in original image training")
    result = {}
    for row in lines(valid):
        messages = row["messages"]
        ref = json.loads(messages[2]["content"])
        result[ref["name"]] = (dict(messages=messages[:2], max_tokens=LIMIT, temperature=0), ref)
    if len(result) != 212 or len(groups) != 212:
        raise ValueError("Unexpected validation set")
    return result


def assert_hash(path, expected):
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(f"Unexpected file hash for {path}")


def save(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False), encoding="utf8")
    tmp.replace(path)


def generate(data):
    import torch
    from peft import PeftModel
    from long_q35 import load, trainer
    assert_hash(SHORT/"adapter_model.safetensors",
                "4f74cd08c2a7a24cdcef245d76d2b18ef81561645a3c2419868427211f362a06")
    folder = OUT/"short32"
    folder.mkdir(exist_ok=True)
    proc, base, _ = load(torch.bfloat16, {"": 0})
    model = PeftModel.from_pretrained(base, str(SHORT)).eval()
    pad = proc.tokenizer.pad_token_id
    todo = [name for name in data if not (folder/(name+".json")).exists()]
    with torch.inference_mode():
        for start in range(0, len(todo), 4):
            names = todo[start:start+4]
            prompts = []
            for name in names:
                messages = [dict(role=m["role"], content=[dict(type="text", text=m["content"])])
                            for m in data[name][0]["messages"]]
                prompts.append(trainer["apply_chat"](proc, messages, True)["input_ids"][0])
            ids = torch.nn.utils.rnn.pad_sequence(prompts, batch_first=True, padding_value=pad, padding_side="left")
            n = ids.shape[1]
            if n + LIMIT > 16384:
                raise ValueError("Prompt exceeds reserved space")
            mask = torch.arange(n)[None, :] >= n - torch.tensor([len(p) for p in prompts])[:, None]
            print("Generating", names, flush=True)
            output = model.generate(input_ids=ids.cuda(), attention_mask=mask.long().cuda(),
                                    do_sample=False, max_new_tokens=LIMIT, pad_token_id=pad)
            for name, tokens in zip(names, output[:, n:]):
                text = proc.tokenizer.decode(tokens, skip_special_tokens=True)
                save(folder/(name+".json"), dict(request=data[name][0], output=text,
                     tokens=int((tokens != pad).sum().item())))
            print(start+len(names), "of", len(todo), flush=True)


def generate_glm(data, receipt):
    from urllib.request import Request, build_opener
    from fireworks_c12 import NoRedirect
    resource = json.loads(receipt.read_bytes())["resource"]
    meta = json.loads((receipt.parent/"preflight.json").read_bytes())
    if receipt.name != "completed.json" or resource != meta["resource"] or not resource.endswith("/models/jamit-c12-glm-02251d3e5dce"):
        raise ValueError("Expected the completed C12 model")
    folder = OUT/"glm"
    folder.mkdir(exist_ok=True)
    for name,(request,_) in data.items():
        path = folder/(name+".json")
        if path.exists():
            if json.loads(path.read_bytes())["model"] != resource:
                raise ValueError("Mixed Fireworks models")
            continue
        req = Request("https://api.fireworks.ai/inference/v1/chat/completions",
                      data=json.dumps(dict(model=resource, **request)).encode(),
                      headers={"Authorization":"Bearer "+os.environ["FIREWORKS_API_KEY"],"Content-Type":"application/json"})
        with build_opener(NoRedirect).open(req,timeout=1200) as response:
            reply = json.load(response)
        choice = reply["choices"][0]
        save(path,dict(model=resource, request=request, output=choice["message"]["content"] or "",
                       tokens=reply["usage"]["completion_tokens"], finish=choice["finish_reason"]))
        print("Completed",name,flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["prepare", "short32", "score", "glm"])
    parser.add_argument("--paid-inference-receipt", type=Path, help="completed.json for explicit paid GLM evaluation")
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    data = cases()
    print(len(data), "assets", sum(bool(b.get("joint")) for _,d in data.values() for b in d["bodies"]), "joints")
    if args.mode == "prepare":
        save(OUT/"requests.json", {k:v[0] for k,v in data.items()})
    if args.mode == "short32":
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["MAX_LENGTH"] = "16384"
        for key, subdir in [("TRITON_HOME", "."), ("TRITON_CACHE_DIR", "triton-cache"),
                            ("TORCHINDUCTOR_CACHE_DIR", "inductor-cache")]:
            os.environ.setdefault(key, str(ROOT/"local-q35"/subdir))
        generate(data)
    if args.mode == "glm":
        if not args.paid_inference_receipt:
            parser.error("Paid evaluation requires --paid-inference-receipt")
        generate_glm(data, args.paid_inference_receipt)
    if args.mode in ("glm","short32","score"):
        from score_c12 import score
        score(data, OUT)

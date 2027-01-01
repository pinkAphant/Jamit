"""Free serverless GLM SFT for the frozen complete-document split."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import urllib.error
import urllib.request

ROOT = Path(__file__).resolve().parents[1] / "exports/catalog"
DATA = ROOT / "fireworks-c12-whole"
WORK = ROOT / "fw-glm"
BASE = "accounts/fireworks/models/glm-5p3-flash"
LIMIT = 16384
SPLITS = {
    "train": (1899, "25d9130408eae9303df743cb48379c2000d9e0234423ed1a6f8258b830059ff0"),
    "valid": (212, "9817713ca962c16f1d17d93332a4bbd05dbe27e45d75c4c56b0e51534c10a4e2"),
}


def inspect_data():
    seen = set()
    for name, (count, digest) in SPLITS.items():
        raw = (DATA / (name + ".jsonl")).read_bytes()
        if hashlib.sha256(raw).hexdigest() != digest:
            raise ValueError("Unexpected split fingerprint for " + name)
        rows = [json.loads(line) for line in raw.splitlines()]
        if len(rows) != count:
            raise ValueError("Unexpected split size")
        for row in rows:
            msg = row["messages"]
            if [m["role"] for m in msg] != ["system","user","assistant"]:
                raise ValueError("Invalid chat roles")
            doc = json.loads(msg[-1]["content"])
            if not doc["bodies"] or doc["name"] in seen:
                raise ValueError("Missing bodies or duplicate document name")
            seen.add(doc["name"])
        if name == "train":
            train = rows
    print("Verified 1,899 complete CAD training documents and 212 separate validation documents.")
    return train


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args):
        return None


def fetch(path, missing_ok=False):
    key = os.getenv("FIREWORKS_API_KEY","").strip()
    if not key:
        raise ValueError("Missing FIREWORKS_API_KEY")
    req = urllib.request.Request("https://api.fireworks.ai/v1/"+path,
                                 headers={"Authorization":"Bearer "+key})
    try:
        with urllib.request.build_opener(NoRedirect).open(req,timeout=30) as response:
            return json.load(response)
    except urllib.error.HTTPError as exc:
        if missing_ok and exc.code == 404:
            return None
        raise RuntimeError(f"Fireworks returned HTTP {exc.code} for {path}") from None


def account():
    accounts = fetch("accounts")["accounts"]
    selected = os.getenv("FIREWORKS_ACCOUNT_ID","").removeprefix("accounts/")
    names = [a["name"] for a in accounts if not selected or a["name"]=="accounts/"+selected]
    if len(names)!=1:
        raise ValueError("Set FIREWORKS_ACCOUNT_ID to select one accessible account.")
    print("Authenticated",names[0])
    return names[0]


def main():
    p=argparse.ArgumentParser()
    p.add_argument("mode",choices=["check","auth","preflight","launch"])
    mode=p.parse_args().mode
    if mode=="auth":
        account()
        return
    rows=inspect_data()
    if mode=="check":
        return
    acct=account()
    os.environ.update(FIREWORKS_ACCOUNT_ID=acct.split("/")[-1], FIREWORKS_TRAINING_TIER="free",
                      WANDB_MODE="disabled", TOKENIZERS_PARALLELISM="false")
    from training.examples.skill_to_weights import common
    from training.recipes import sft_loop
    from fireworks.training.sdk.client import TrainingTier, TRAINING_TIER_ENV, TRAINING_TIER_HEADER
    tier = TrainingTier(os.environ[TRAINING_TIER_ENV])
    if tier is not TrainingTier.FREE or TRAINING_TIER_HEADER != "Fireworks-Training-Tier":
        raise RuntimeError("Cannot verify the Fireworks free training tier")
    print(f"SDK request setting: {TRAINING_TIER_HEADER}={tier.value}")
    from training.utils.supervised import render_messages_to_datums
    if common.BASE_MODEL!=BASE:
        raise RuntimeError("Cookbook base model changed")
    print("Counting GLM tokens. No training job has been started.")
    _, renderer=common.load_tokenizer_and_renderer()
    accepted,skipped=[],[]
    total=0
    for i,row in enumerate(rows):
        datum,=render_messages_to_datums(row["messages"],renderer=renderer,reduction="mean")
        length=len(datum.token_ids)
        if not any(w>0 for w in datum.token_weights):
            raise ValueError(f"No supervised tokens on row {i}")
        if length>LIMIT:
            skipped.append(dict(index=i,tokens=length))
            continue
        accepted.append(row)
        total+=length
    payload="".join(json.dumps(row,ensure_ascii=False)+"\n" for row in accepted).encode()
    model="jamit-c12-glm-"+hashlib.sha256(payload).hexdigest()[:12]
    resource=acct+"/models/"+model
    work=WORK/acct.split("/")[-1]/model
    work.mkdir(parents=True,exist_ok=True)
    summary=dict(resource=resource,tier="free",tokens=total,rows=len(accepted),overlength=skipped)
    (work/"preflight.json").write_text(json.dumps(summary,indent=2))
    print(f"GLM preflight: {len(accepted)} training rows, {total} tokens, {len(skipped)} oversized rows.")
    print("Report",work/"preflight.json")
    if len(accepted)<0.95*len(rows):
        raise RuntimeError("Over 5% of documents exceed the limit. Review the report before training.")
    data=work/"train.jsonl"
    log=work/"fit"
    cfg=sft_loop.Config(serverless=True,training_tier=tier.value,log_path=str(log),
        base_model=BASE,tokenizer_model=common.TOKENIZER_MODEL,renderer_name=common.RENDERER_NAME,
        dataset=str(data),lora_rank=16,max_seq_len=LIMIT,epochs=1,batch_size=4,
        learning_rate=1e-4,dcp_save_interval=25,weight_decay=0.,render_workers=1,output_model_id=model)
    if cfg.training_tier!="free" or not cfg.serverless:
        raise RuntimeError("Only free serverless training is permitted")
    print(f"Recipe verified: serverless={cfg.serverless}, training_tier={cfg.training_tier}")
    if mode=="preflight":
        return
    if fetch(resource,missing_ok=True) is not None:
        print("Model already registered",resource)
        return
    if log.exists():
        raise RuntimeError(f"Previous submission found. Check Fireworks before retrying. Logs in {log}")
    log.mkdir()
    data.write_bytes(payload)
    print("Submitting free serverless LoRA",resource)
    runtime=common.SkillRuntime()
    try:
        result=sft_loop.main(cfg,runtime=runtime)
        if not result.get("steps"):
            raise RuntimeError("No completed updates reported")
        (work/"completed.json").write_text(json.dumps(dict(resource=resource,steps=result["steps"])))
        print("Completed",result["steps"],"updates for",resource)
    finally:
        runtime.close()


if __name__=="__main__":
    main()

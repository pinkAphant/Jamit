"""One Kaggle session of NF4 C12 training or validation, resumed from private Hub commits."""
import hashlib
import json
import random
import time
from pathlib import Path
from tempfile import TemporaryDirectory

BASE = "pragmaticcs/PentaCoder-9B"
REPO = "pifreak/jamit-c12-pentacoder-9b"
DATASET = "pifreak/jamit-c12-16k"
REV = "cc9bac252083a0657a3cd3a44dc395d7bcadf078"
HASH = {"train":"25d9130408eae9303df743cb48379c2000d9e0234423ed1a6f8258b830059ff0",
        "valid":"9817713ca962c16f1d17d93332a4bbd05dbe27e45d75c4c56b0e51534c10a4e2"}
BATCH = 4
LIMIT = 16384


def split(path, name):
    rows = [r["messages"] for r in map(json.loads, Path(path).read_bytes().splitlines()) if r["task"] == "whole"]
    payload = "".join(json.dumps(dict(messages=m), ensure_ascii=False)+"\r\n" for m in rows)
    if hashlib.sha256(payload.encode()).hexdigest() != HASH[name]:
        raise ValueError("Dataset differs from GLM " + name)
    return rows


def encode(tok, messages, train):
    def render(turns, prompt):
        return tok.apply_chat_template(turns, tokenize=True, add_generation_prompt=prompt,
                                       enable_thinking=False, return_dict=False)
    prefix = render(messages[:2], True)
    if not train:
        if len(prefix)+16000 > LIMIT:
            raise ValueError("Validation prompt too long")
        return prefix
    ids = render(messages, False)
    if ids[:len(prefix)] != prefix or not len(prefix) < len(ids) <= LIMIT:
        raise ValueError(f"Assistant boundary or 16K limit failed at {len(ids)} tokens")
    return ids, len(prefix)


def check_revision(info):
    if info.private is not True:
        raise RuntimeError("Destination must be private")
    return info.sha


def run(start):
    import torch
    from kaggle_secrets import UserSecretsClient
    from huggingface_hub import HfApi, snapshot_download
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from peft import LoraConfig, PeftModel, get_peft_model
    from torch.nn.attention import sdpa_kernel, SDPBackend
    from torch.utils.checkpoint import checkpoint
    from unittest.mock import patch

    deadline = start + 11*3600
    api = HfApi(token=UserSecretsClient().get_secret("HF_TOKEN"))
    if api.whoami()["name"] != "pifreak":
        raise RuntimeError("Expected HF account pifreak")
    def dataset(name):
        path = api.hf_hub_download(DATASET, name+".jsonl", repo_type="dataset", revision=REV)
        return split(path, name)
    train, valid = dataset("train"), dataset("valid")
    random.Random(97).shuffle(train)
    api.create_repo(REPO, private=True, exist_ok=True)
    info = api.model_info(REPO)
    head = check_revision(info)
    files = {x.rfilename for x in info.siblings}
    if "run.json" not in files and files - {".gitattributes"}:
        raise RuntimeError("Unexpected files in adapter repo")
    previous = None
    if "run.json" in files:
        previous = json.loads(Path(api.hf_hub_download(REPO,"run.json",revision=head)).read_bytes())
    revision = previous["revision"] if previous else api.model_info(BASE).sha
    recipe = dict(base=BASE, revision=revision, dataset=REV, batch=BATCH, seed=97, rank=8, lr=5e-5)
    if previous and any(previous[k] != v for k,v in recipe.items()):
        raise ValueError("Incompatible checkpoint")
    step = previous["step"] if previous else 0
    print("Starting from update", step, recipe, flush=True)
    cfg = AutoConfig.from_pretrained(BASE, revision=revision)
    if cfg.model_type != "qwen3_5_text" or getattr(cfg, "num_experts", 0) or cfg.max_position_embeddings < LIMIT:
        raise ValueError("Unexpected architecture or context")
    tok = AutoTokenizer.from_pretrained(BASE, revision=revision)
    rows = [encode(tok,m,True) for m in train]
    prompts = [encode(tok,m,False) for m in valid]
    print("Training documents",len(rows),"tokens",sum(len(x) for x,_ in rows),
          "longest",max(len(x) for x,_ in rows),"validation",len(prompts),flush=True)
    torch.manual_seed(97)
    quant = BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type="nf4",
                              bnb_4bit_use_double_quant=True,bnb_4bit_compute_dtype=torch.float16)
    base = AutoModelForCausalLM.from_pretrained(BASE, revision=revision, quantization_config=quant,
        dtype=torch.float16, device_map={"":0}, attn_implementation="sdpa", use_kernels=False)
    if not base.is_loaded_in_4bit:
        raise RuntimeError("NF4 load failed")
    base.requires_grad_(False)
    if previous:
        folder = Path(snapshot_download(REPO, revision=head, token=api.token,
                       allow_patterns=["adapter_*","resume.pt"]))
        model = PeftModel.from_pretrained(base, str(folder), is_trainable=True)
    else:
        model = get_peft_model(base,LoraConfig(r=8,lora_alpha=16,lora_dropout=0,task_type="CAUSAL_LM",
            target_modules=["q_proj","v_proj","in_proj_qkv","out_proj"]))
    params = [p for p in model.parameters() if p.requires_grad]
    for p in params:
        p.data = p.data.float()
    opt = torch.optim.AdamW(params, lr=recipe["lr"], foreach=False)
    model.print_trainable_parameters()

    def upload(directory, label):
        nonlocal head
        if check_revision(api.model_info(REPO)) != head:
            raise RuntimeError("Remote changed during run")
        commit = api.upload_folder(folder_path=directory, repo_id=REPO, parent_commit=head, commit_message=label)
        head = commit.oid
        print(label,head,flush=True)

    def save():
        with TemporaryDirectory() as directory:
            dest = Path(directory)
            model.save_pretrained(dest, safe_serialization=True, save_embedding_layers=False)
            torch.save(dict(step=step,optimizer=opt.state_dict(),cpu=torch.get_rng_state(),
                            gpu=torch.cuda.get_rng_state()),dest/"resume.pt")
            (dest/"run.json").write_text(json.dumps(dict(recipe,step=step,rows=min(step*BATCH,len(rows)),
                peak_bytes=torch.cuda.max_memory_allocated(),complete=step*BATCH>=len(rows))))
            upload(dest, f"C12 update {step}")

    if step*BATCH < len(rows):
        from transformers.integrations import sdpa_attention
        for layer in base.model.layers:
            def blocked(x, fn=layer.mlp.forward):
                return torch.cat([checkpoint(fn,t,use_reentrant=False) if torch.is_grad_enabled()
                                  else fn(t) for t in x.split(1024,dim=1)],dim=1)
            layer.mlp.forward = blocked
        model.enable_input_require_grads()
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant":True})
        model.train()

        def backward(ids, n, divisor):
            x = torch.tensor([ids],device="cuda")
            with patch.object(sdpa_attention,"use_gqa_in_sdpa",new=lambda *a,**kw:False), sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION):
                with torch.autograd.graph.save_on_cpu(pin_memory=True):
                    h = base.model(input_ids=x,use_cache=False).last_hidden_state
                return head_backward(base.lm_head,h[0,n-1:-1],x[0,n:],divisor,chunk=64)

        # Exercise full context with no optimizer update or data cursor movement.
        ids,n = max(rows,key=lambda pair:len(pair[0]))
        loss = backward(ids+[tok.eos_token_id]*(LIMIT-len(ids)),n,1)
        norm = torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
        if not norm.item():
            raise RuntimeError("No LoRA gradient")
        opt.zero_grad(set_to_none=True)
        print("16384 backward passed",loss,"peak MiB",torch.cuda.max_memory_allocated()/2**20,flush=True)
        if previous:
            state = torch.load(folder/"resume.pt",map_location="cpu",weights_only=True)
            if state["step"] != step:
                raise ValueError("Checkpoint mismatch")
            opt.load_state_dict(state["optimizer"])
            torch.set_rng_state(state["cpu"])
            torch.cuda.set_rng_state(state["gpu"])
            del state
        while step*BATCH < len(rows):
            batch = rows[step*BATCH:(step+1)*BATCH]
            loss = sum(backward(ids,n,len(batch)) for ids,n in batch)/len(batch)
            torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
            opt.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            print("Update",step,"loss",loss,flush=True)
            stop = time.monotonic() >= deadline
            if step%25 == 0 or stop or step*BATCH >= len(rows):
                save()
            if stop:
                return
        model.gradient_checkpointing_disable()
        model.disable_input_require_grads()

    model.eval()
    opt.state.clear()
    torch.cuda.empty_cache()
    with torch.inference_mode(), TemporaryDirectory() as directory:
        count = 0
        for m,prefix in zip(valid,prompts):
            name = json.loads(m[2]["content"])["name"]
            if "dense/"+name+".json" in files:
                continue
            x = torch.tensor([prefix],device="cuda")
            out = model.generate(input_ids=x,attention_mask=torch.ones_like(x),max_new_tokens=16000,
                                 do_sample=False,use_cache=True)[0,len(prefix):]
            sample = dict(request=dict(messages=m[:2],max_tokens=16000,temperature=0),
                          tokens=len(out),output=tok.decode(out,skip_special_tokens=True))
            path = Path(directory)/"dense"/(name+".json")
            path.parent.mkdir(exist_ok=True)
            path.write_text(json.dumps(sample))
            count += 1
            if count%4 == 0:
                upload(directory,"C12 generation through "+name)
                for saved in path.parent.glob("*.json"):
                    saved.unlink()
            if time.monotonic() >= deadline:
                break
        if count%4:
            upload(directory,"C12 validation progress")

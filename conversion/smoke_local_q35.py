"""Exercise a real image and target on a reduced, randomly initialized Qwen3.5."""
import torch
import json
import tempfile
import still_q35 as s
from transformers import Qwen3_5Config
from peft import get_peft_model

proc=s.processor()
s.check_inputs(proc)
with tempfile.TemporaryDirectory(dir=s.ROOT) as d:
    proc.save_pretrained(d)
    assert (s.Path(d)/'tokenizer.json').stat().st_size>1e6
cfg=Qwen3_5Config.from_pretrained(proc.source)
t=cfg.text_config
t.hidden_size=128
t.intermediate_size=256
t.num_hidden_layers=4
t.layer_types=t.layer_types[:4]
t.num_attention_heads=4
t.num_key_value_heads=2
t.linear_num_key_heads=2
t.linear_num_value_heads=4
v=cfg.vision_config
v.depth=1
v.hidden_size=64
v.intermediate_size=128
v.num_heads=4
v.out_hidden_size=128
net=get_peft_model(s.Qwen3_5ForConditionalGeneration(cfg).cuda().bfloat16(),s.trainer['lora_config']())
with (s.ROOT/'clean/train.jsonl').open(encoding='utf8') as f:
    r=next(row for row in map(json.loads,f) if row['photo'])
m=s.trainer['messages'](s.ROOT/'clean',r)
n=s.trainer['apply_chat'](proc,m,True)['input_ids'].shape[1]
m.append({'role':'assistant','content':[{'type':'text','text':r['target']}]})
b=s.trainer['apply_chat'](proc,m,False).to('cuda')
b['labels']=b['input_ids'].clone()
b['labels'][:,:n]=-100
opt=torch.optim.AdamW([p for p in net.parameters() if p.requires_grad])
with torch.autocast('cuda',dtype=torch.bfloat16):
    loss=net(**b,use_cache=False).loss
loss.backward()
norm=torch.nn.utils.clip_grad_norm_(net.parameters(),1,error_if_nonfinite=True)
assert norm>0 and torch.isfinite(loss)
opt.step()
print('Reduced model GPU test passed',torch.cuda.get_device_name(),loss.item(),norm.item(),r['photo'])

"""Local GPU smoke test. Random reduced model, no checkpoint download."""
import torch, runpy
from pathlib import Path
from transformers import Qwen3_5Config, Qwen3_5ForConditionalGeneration,Qwen3VLProcessor
from peft import get_peft_model
root=Path(__file__).resolve().parents[1]/'exports/catalog'
cfg=Qwen3_5Config(text_config=dict(vocab_size=512,hidden_size=128,intermediate_size=256,num_hidden_layers=4,num_attention_heads=4,num_key_value_heads=2,head_dim=32,linear_key_head_dim=32,linear_value_head_dim=32,linear_num_key_heads=2,linear_num_value_heads=4,rope_parameters=dict(rope_type='default',rope_theta=1000000.,partial_rotary_factor=1.,mrope_section=[6,5,5])),vision_config=dict(depth=1,hidden_size=64,intermediate_size=128,num_heads=4,out_hidden_size=128),image_token_id=500,video_token_id=501,vision_start_token_id=502,vision_end_token_id=503)
model=Qwen3_5ForConditionalGeneration(cfg).cuda().bfloat16()
trainer=runpy.run_path(str(root/'pr5-e1c6a69.py'))
model=get_peft_model(model,trainer['lora_config']())
params=[p for p in model.parameters() if p.requires_grad]
optimizer=torch.optim.AdamW(params,lr=.0001)
tokens=torch.randint(1,490,(1,64),device='cuda')
tokens[0,:3]=torch.tensor([502,500,503])
labels=tokens.clone();labels[:,:20]=-100
with torch.autocast('cuda',dtype=torch.bfloat16):
    loss=model(input_ids=tokens,attention_mask=torch.ones_like(tokens),pixel_values=torch.rand(4,1536,device='cuda'),image_grid_thw=torch.tensor([[1,2,2]],device='cuda'),mm_token_type_ids=(tokens==500).long(),labels=labels,use_cache=False).loss
loss.backward()
norm=torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
assert norm>0 and torch.isfinite(loss)
optimizer.step()
print(torch.cuda.get_device_name(),len(params),loss.item(),norm.item())

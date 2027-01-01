"""Load the pinned Qwen still-image inputs without requiring a video decoder."""
from pathlib import Path
import json
import runpy
import shutil
import sys
from transformers import AutoTokenizer, AutoImageProcessor, Qwen3VLProcessor, Qwen3_5ForConditionalGeneration
from huggingface_hub import snapshot_download

ROOT = Path(__file__).resolve().parents[1]/'exports/catalog'
trainer = runpy.run_path(str(ROOT/'pr5-e1c6a69.py'))
model_id = trainer['BASE_MODEL']
revision = trainer['BASE_REVISION']
files = ['chat_template.jinja','tokenizer.json','tokenizer_config.json','preprocessor_config.json',
         'video_preprocessor_config.json','config.json']


class StillProcessor(Qwen3VLProcessor):
    @classmethod
    def get_attributes(cls):
        return ['image_processor','tokenizer']

    def save_pretrained(self, folder, **kwargs):
        # Keep the original processor metadata portable to standard AutoProcessor installations.
        Path(folder).mkdir(exist_ok=True,parents=True)
        for name in files:
            if name != 'config.json':
                shutil.copyfile(self.source/name,Path(folder)/name)


def processor():
    try:
        path = Path(snapshot_download(model_id, revision=revision, local_files_only=True))
    except FileNotFoundError:
        path = None
    if path is None or not all((path/name).is_file() for name in files):
        path = Path(snapshot_download(model_id,revision=revision,allow_patterns=files))
    proc = StillProcessor(image_processor=AutoImageProcessor.from_pretrained(path,backend='pil'),
                          tokenizer=AutoTokenizer.from_pretrained(path),
                          chat_template=(path/'chat_template.jinja').read_text(encoding='utf8'))
    proc.source=path
    return proc


def check_inputs(proc):
    seen=set()
    with (ROOT/'clean/train.jsonl').open(encoding='utf8') as f:
        for line in f:
            row=json.loads(line)
            if row['task'] in seen:
                continue
            messages=trainer['messages'](ROOT/'clean',row)
            prefix=trainer['apply_chat'](proc,messages,True)['input_ids']
            messages.append({'role':'assistant','content':[{'type':'text','text':row['target']}]})
            batch=trainer['apply_chat'](proc,messages,False)
            assert (prefix==batch['input_ids'][:,:prefix.shape[1]]).all()
            assert ('pixel_values' in batch)==bool(row['photo'])
            print(row['task'],batch['input_ids'].shape,'prefix OK',flush=True)
            seen.add(row['task'])
            if len(seen)==2:return
    raise ValueError('Expected both image and text inputs')


def load(dtype,device_map=None):
    proc=processor()
    check_inputs(proc)
    print('Loading pinned Qwen3.5-2B weights',flush=True)
    # Keep CUDA SDPA without fetching optional Hub kernels on model load.
    model=Qwen3_5ForConditionalGeneration.from_pretrained(model_id,revision=revision,
        dtype=dtype,device_map=device_map,attn_implementation='sdpa',use_kernels=False)
    return proc,model,model_id


if __name__=='__main__':
    if '--inputs-only' in sys.argv:
        check_inputs(processor())
    else:
        train=trainer['train']
        train.__globals__['load_processor_and_model']=load
        trainer['main']()

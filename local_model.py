"""Local, text-only Qwen inference with the trained Jamit adapter. The model process never evaluates its output."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys


BASE_MODEL = 'Qwen/Qwen3.5-2B'
BASE_REVISION = '15852e8c16360a2fea060d615a32b45270f8a8fc'
ADAPTER = 'pifreak/jamit-c12-qwen35-2b-short32'
ADAPTER_REVISION = '76f4b274d6c82f2ebfc689359a1087f501d01893'
ADAPTER_HASH = '4f74cd08c2a7a24cdcef245d76d2b18ef81561645a3c2419868427211f362a06'
C12_SYSTEM = 'Output only the requested JSON value. Preserve dimensions, materials and joint frames.'
SUFFIX = ' Return KHR3 CAD JSON at path [] using SI meters.'
MAX_TOKENS = 16384
ROOT = Path(__file__).resolve().parent

# Mirror khr3.train.TASKS['jamit_cad']; the published 0.43.0 wheel predates it.
INSTRUCTION = (
    'Return compact KHR3 0.43.0 constructor Python only. Do not import modules, '
    'call the compiler, or wrap the program in markdown. Constructors body, box, '
    'capsule, document, param and solid are already in scope, along with range, abs, '
    'min, max, sin, cos, sqrt, radians, pi and tau. Use assignments, for loops, list '
    'comprehensions, append, literals and arithmetic. Create named parts with '
    'real-scale dimensions in meters, +Y up, front +Z and floor Y=0. End with '
    'cad = document("Name", *bodies).'
)
# The hosted base model still uses the constructor task.
BASE_GUIDE = """
Choose the shape, dimensions and material for the requested object. Model boxes at their centers. First assign each dimension and hex color to a variable. Here are example patterns. Replace ... with numbers and hex colors; change parts and choose an informative document name.
Example for a table or bench with four legs:
Here w and d are width and depth, h is the support height, t is the thin panel thickness (2-5 cm), s is the slender leg width (4-7 cm).
w = ...
d = ...
h = ...
t = ...
s = ...
paint = "#..."
x = w/2-s
z = d/2-s
top = body("Top", box(w, t, d, at=[0, h+t/2, 0], color=paint))
a = body("A", box(s, h, s, at=[-x, h/2, -z], color=paint))
b = body("B", box(s, h, s, at=[x, h/2, -z], color=paint))
c = body("C", box(s, h, s, at=[-x, h/2, z], color=paint))
e = body("E", box(s, h, s, at=[x, h/2, z], color=paint))
cad = document("Title", top, a, b, c, e)

Example for a vertical hinged panel with a post:
h = ...
w = ...
t = ...
post = body("Post", box(t, h, t, at=[-t/2,h/2,0], color="#..."))
door = body("Door", box(w, h, t, at=[w/2,h/2,0], color="#..."), motion="dynamic", joint={"kind":"revolute", "parent":"Post", "anchor":{"worldPivot":[0,0,0],"worldAxis":[0,1,0]},"rangeDeg":[0,90]})
cad = document("Title", post, door)
Example for a single cube or rectangular block (no legs, no top):
w = ...
h = ...
d = ...
part = body("Block", box(w, h, d, at=[0, h/2, 0], color="#..."))
cad = document("Title", part)
Use only the parts the user needs. Use exactly one body for a cube. No comments.
"""


def c12_messages(prompt):
    brief = prompt.strip().removesuffix(SUFFIX)
    if not brief.lower().startswith("model "):
        brief = "Model " + brief
    if not brief.endswith(" as editable CAD."):
        brief = brief.rstrip(".") + " as editable CAD."
    return [{"role": "system", "content": C12_SYSTEM}, {"role": "user", "content": brief + SUFFIX}]


def editor_source(raw):
    def unique(pairs):
        if len(dict(pairs)) != len(pairs):
            raise ValueError("Duplicate CAD field")
        return dict(pairs)
    doc = json.loads(raw, object_pairs_hook=unique)
    json.dumps(doc, allow_nan=False)
    if not isinstance(doc, dict) or not doc.get("bodies"):
        raise ValueError("Expected a whole KHR3 CAD document")
    return "cad = " + repr(doc)


def verify_adapter(folder):
    if hashlib.sha256((Path(folder)/"adapter_model.safetensors").read_bytes()).hexdigest() != ADAPTER_HASH:
        raise ValueError("Short32 weight checksum mismatch")


def load():
    import torch
    from huggingface_hub import snapshot_download

    if not torch.backends.mps.is_available():
        raise RuntimeError('Local generation requires Apple MPS. Check the PyTorch setup in README.')
    weights = snapshot_download(BASE_MODEL, revision=BASE_REVISION)
    adapter = snapshot_download(ADAPTER, revision=ADAPTER_REVISION)
    return load_weights(weights, adapter, 'mps')


def load_weights(weights, adapter, device):
    import torch
    import transformers as tf
    from peft import PeftModel

    verify_adapter(adapter)
    tokenizer = tf.AutoTokenizer.from_pretrained(weights)
    cls = tf.Qwen3_5ForConditionalGeneration
    model = cls.from_pretrained(weights, dtype=torch.bfloat16, attn_implementation='sdpa', use_kernels=False).to(device)
    model = PeftModel.from_pretrained(model, str(adapter)).to(device)
    return tokenizer, model.eval()


def infer(tokenizer, model, prompt):
    import torch

    messages = c12_messages(prompt)
    inputs = tokenizer.apply_chat_template(messages, tokenize=True, return_dict=True, return_tensors='pt',
                                           enable_thinking=False, add_generation_prompt=True).to(model.device)
    with torch.inference_mode():
        output = model.generate(**inputs, max_new_tokens=MAX_TOKENS, do_sample=False)
    tokens = output[0, inputs['input_ids'].shape[1]:].tolist()
    return dict(source=tokenizer.decode(tokens, skip_special_tokens=True), format="c12-json", tokens=len(tokens),
                truncated=len(tokens) >= MAX_TOKENS and tokens[-1] != tokenizer.eos_token_id)


def serve():
    os.environ.update(HF_HUB_DISABLE_TELEMETRY='1', HF_HUB_DISABLE_PROGRESS_BARS='1')
    loaded = None
    for line in sys.stdin:
        try:
            if loaded is None:
                loaded = load()
            result = infer(*loaded, json.loads(line))
        except Exception as error:
            result = {'error': f'{type(error).__name__}: {error}'[:800]}
        print(json.dumps(result), flush=True)


class LocalModel:
    """One lazily started worker, owned by the desktop's serial job queue."""

    name = f'Qwen3.5-2B + {ADAPTER}'
    settings = dict(base=BASE_MODEL, revision=BASE_REVISION, adapter=ADAPTER, adapter_revision=ADAPTER_REVISION, device='mps')

    def __init__(self):
        self.process = None

    def generate(self, prompt):
        if self.process is None or self.process.poll() is not None:
            python = ROOT / '.venv-model/bin/python'
            if not python.is_file():
                raise RuntimeError('Set up .venv-model using requirements-model.txt. See README.')
            self.process = subprocess.Popen([str(python), '-I', '-u', str(Path(__file__).resolve())],
                                            stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
        proc = self.process
        try:
            proc.stdin.write(json.dumps(prompt) + '\n')
            proc.stdin.flush()
            line = proc.stdout.readline()
            if not line:
                raise OSError(f'worker exited with code {proc.wait()}')
            reply = json.loads(line)
        except (OSError, ValueError) as error:
            self.close()
            raise RuntimeError(f'Local model stopped: {error}') from error
        if 'error' in reply:
            raise RuntimeError(reply['error'])
        return reply

    def close(self):
        if self.process is not None:
            with self.process as proc:
                proc.kill()
            self.process = None


if __name__ == '__main__':
    serve()

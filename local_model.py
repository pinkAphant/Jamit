"""Local, text-only Qwen inference. The model process never evaluates its output."""
import json
import os
from pathlib import Path
import select
import subprocess
import sys


BASE_MODEL = 'Qwen/Qwen3.5-2B'
BASE_REVISION = '15852e8c16360a2fea060d615a32b45270f8a8fc'
MAX_TOKENS = 1536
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
# Only the unadapted base gets syntax examples. They're part of every base
# request, not programs to select or execute when generation fails.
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


def snapshot():
    home = Path(os.getenv('HF_HOME', '~/.cache/huggingface')).expanduser()
    hub = Path(os.getenv('HF_HUB_CACHE', home / 'hub')).expanduser()
    return hub / ('models--' + BASE_MODEL.replace('/', '--')) / 'snapshots' / BASE_REVISION


def check_files(weights, adapter):
    files = ('config.json', 'tokenizer.json', 'chat_template.jinja')
    if not all((weights / name).is_file() for name in files) or not any(weights.glob('*.safetensors')):
        raise RuntimeError(f'Cache {BASE_MODEL} at revision {BASE_REVISION} locally. See README.')
    if adapter is not None:
        if not all((adapter / name).is_file() for name in ('adapter_config.json', 'adapter_model.safetensors')):
            raise RuntimeError('Missing local adapter. Fix JAMIT_ADAPTER or unset it for base generation.')
        config = json.loads((adapter / 'adapter_config.json').read_text())
        if config.get('base_model_name_or_path') != BASE_MODEL or config.get('revision') not in (None, BASE_REVISION):
            raise RuntimeError('The adapter does not match the pinned Qwen3.5-2B base.')


def load(weights, adapter):
    import torch
    import transformers as tf

    if not torch.backends.mps.is_available():
        raise RuntimeError('Local generation requires Apple MPS. Check the PyTorch setup in README.')
    tokenizer = tf.AutoTokenizer.from_pretrained(weights, local_files_only=True)
    cls = getattr(tf, 'AutoModelForMultimodalLM', None) or tf.AutoModelForImageTextToText
    model = cls.from_pretrained(weights, local_files_only=True, dtype=torch.bfloat16,
                                attn_implementation='sdpa').to('mps')
    if adapter is not None:
        try:
            from peft import PeftModel
        except ImportError as error:
            raise RuntimeError('Install peft in .venv-model to use JAMIT_ADAPTER.') from error
        model = PeftModel.from_pretrained(model, str(adapter), local_files_only=True).to('mps')
    return tokenizer, model.eval()


def infer(tokenizer, model, prompt, adapted):
    import torch

    messages = [
        {'role': 'system', 'content': INSTRUCTION if adapted else INSTRUCTION + BASE_GUIDE},
        {'role': 'user', 'content': prompt},
    ]
    inputs = tokenizer.apply_chat_template(messages, tokenize=True, return_dict=True, return_tensors='pt',
                                           enable_thinking=False, add_generation_prompt=True).to('mps')
    with torch.inference_mode():
        output = model.generate(**inputs, max_new_tokens=MAX_TOKENS, do_sample=False)
    tokens = output[0, inputs['input_ids'].shape[1]:].tolist()
    return dict(source=tokenizer.decode(tokens, skip_special_tokens=True), tokens=len(tokens),
                truncated=len(tokens) >= MAX_TOKENS and tokens[-1] != tokenizer.eos_token_id)


def serve():
    os.environ.update(HF_HUB_OFFLINE='1', HF_HUB_DISABLE_TELEMETRY='1', HF_HUB_DISABLE_PROGRESS_BARS='1')
    weights = snapshot()
    adapter = Path(sys.argv[1]) if len(sys.argv) > 1 else None
    loaded = None
    for line in sys.stdin:
        try:
            if loaded is None:
                check_files(weights, adapter)
                loaded = load(weights, adapter)
            result = infer(*loaded, json.loads(line), adapter is not None)
        except Exception as error:
            result = {'error': str(error)[:500] or type(error).__name__}
        print(json.dumps(result), flush=True)


class LocalModel:
    """One lazily started worker, owned by the desktop's serial job queue."""

    def __init__(self):
        self.process = None
        adapter = os.getenv('JAMIT_ADAPTER')
        self.adapter = Path(adapter).expanduser().resolve() if adapter else None
        mode = f'adapter: {self.adapter.name}' if self.adapter else 'base with examples · no adapter'
        self.label = f'Qwen3.5-2B · {mode} · MPS'

    def generate(self, prompt):
        if self.process is None or self.process.poll() is not None:
            check_files(snapshot(), self.adapter)
            python = ROOT / '.venv-model/bin/python'
            if not python.is_file():
                raise RuntimeError('Set up .venv-model using requirements-model.txt. See README.')
            args = [str(python), '-I', '-u', str(Path(__file__).resolve())]
            if self.adapter:
                args.append(str(self.adapter))
            self.process = subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
        proc = self.process
        try:
            proc.stdin.write(json.dumps(prompt) + '\n')
            proc.stdin.flush()
            if not select.select([proc.stdout], [], [], 240)[0]:
                raise TimeoutError('Local generation exceeded four minutes.')
            reply = json.loads(proc.stdout.readline())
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

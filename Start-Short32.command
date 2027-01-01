#!/bin/zsh
set -eu
cd "${0:A:h}"
export PATH="/opt/homebrew/bin:/usr/local/bin:$PATH"
[[ -x .venv/bin/python ]] || python3.11 -m venv .venv
[[ -x .venv-model/bin/python ]] || python3.11 -m venv .venv-model
.venv/bin/python -m pip install -r requirements.txt
.venv-model/bin/python -m pip install -r requirements-model.txt
if ! .venv-model/bin/python -c 'from huggingface_hub import get_token; import sys; sys.exit(not get_token())'; then
    .venv-model/bin/hf auth login
fi
.venv-model/bin/python -c 'import torch; assert torch.backends.mps.is_available(), "Apple MPS unavailable"; print("MPS available",torch.__version__)'
.venv/bin/python -u - <<'PY'
from app import build, GenerationError
from local_model import LocalModel
from pathlib import Path
from khr3 import read_glb
model = LocalModel()
print("Generating with",model.name)
try:
    data = build("c12 ct bay rowhouse door 1000x2200", model)
    doc = read_glb(data)["document"]
    out = Path("exports/mac-short32/door.glb")
    out.parent.mkdir(parents=True,exist_ok=True)
    out.write_bytes(data)
    print("Compiled",out.resolve(),doc["name"],"joints",sum("joint" in b for b in doc["bodies"]))
except GenerationError as error:
    failed = Path("exports/mac-short32/failed-door.txt")
    failed.parent.mkdir(parents=True, exist_ok=True)
    failed.write_text(error.source, encoding="utf-8")
    print("Door test failed.", error, "Saved output to", failed.resolve())
finally:
    model.close()
PY
exec ./Jamit.command

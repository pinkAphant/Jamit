# Jamit

Jamit makes editable KHR3 CAD on an Apple silicon Mac. Generate defaults to the
local **Qwen3.5-2B base**, which is experimental, not a trained Jamit adapter.
It can miss details, misplace parts or produce invalid code. A **Fireworks**
switch sends the same prompt to Fireworks.ai with `max_tokens` 16000. Inspect
the geometry and Assembly tab before using either path.

## Mac setup

Use an OpenGL 4.1 desktop, Apple MPS with bfloat16 support and Python 3.11.
The desktop and inference environments are separate, so an existing desktop
environment can be kept. Setup requires local package wheels or package access.

```sh
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
python3.11 -m venv .venv-model
.venv-model/bin/python -m pip install -r requirements-model.txt
```

Before launch, provision the complete **Qwen/Qwen3.5-2B** snapshot, revision
`15852e8c16360a2fea060d615a32b45270f8a8fc`, in the Hugging Face cache. By default
this is `~/.cache/huggingface/hub/models--Qwen--Qwen3.5-2B/snapshots/15852e8c16360a2fea060d615a32b45270f8a8fc/`.
Keep the referenced blobs if copying a symlinked snapshot. `HF_HUB_CACHE` can
point to another local hub directory. Jamit never downloads missing weights.

Double-click **Jamit.command** or run `./Jamit.command` in Terminal. The launcher
includes Homebrew on PATH for Macs using an existing Node.js 22+ installation.
The editor and compiler work even without the model. The first prompt starts
the worker and loads the weights; later prompts reuse them until you quit.

For an optional compatible local LoRA, install `peft` into `.venv-model` and
launch with `JAMIT_ADAPTER=/path/to/adapter ./Jamit.command`. It needs
`adapter_config.json` and `adapter_model.safetensors` for the pinned base.
If explicitly configured but unavailable, generation fails. Unset the variable
and relaunch to use the labeled base. No trained adapter is bundled.

## Desktop controls

- Drag to orbit, scroll to zoom, and click a moving body or use **Toggle joints** to preview its motion.
- Describe a design and press **Enter** or click **Generate**. Try `Teakwood Finer Table`. Include dimensions in meters and the desired colors.
- The **Local / Fireworks** switch chooses the generator. Local stays offline. Fireworks needs `FIREWORKS_API_KEY` in the environment or a gitignored `.env` next to the launcher. Hosted calls always send `max_tokens` 16000.
- Open **Tools → Python & CAD** (⌘K). Edit **Python** and use **Build Python** to recompile without inference. **Native CAD** and **Assembly** show the document and static geometry diagnostics. **Load returned Python** lets you replace an unsent draft after a background job. Failed builds keep the last good scene and export.
- **Pile mode** stacks successive builds. Turning it off keeps the latest build.
- **Export GLB** saves the newest artifact and its embedded KHR3 document in the authored pose.

## Offline checks

```sh
.venv/bin/python -m unittest -v
JAMIT_TEST_MPS=1 .venv/bin/python -m unittest -v test_desktop.Controls.test_real_generation
```

The second command runs real offline generation and needs the model setup above.
Controls are tested offscreen; these checks don't exercise OpenGL rendering.

## Legacy library and notebook (separate from the desktop)

Keep the CubicWave archive at `../CubicWave/khr3-documents.jsonl.gz`. Individual JSON files in `../CubicWave/khr3/` speed up lookup. To retrain the lexical ranker, run `.venv/bin/python tiny.py`.

For Kaggle, import `Jamit.ipynb`, attach the archive as private input, and enable package installation. The last cell writes `jamit.glb` for download. Regenerate the notebook with `.venv/bin/python notebook.py` after changing its embedded Python modules.

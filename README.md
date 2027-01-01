# Jamit

Jamit makes editable KHR3 CAD on an Apple silicon Mac. The switch above the
prompt picks where Generate runs. **Local** runs Qwen3.5-2B with the trained
`pifreak/jamit-c12-qwen35-2b-short32` LoRA on MPS. **Fireworks** sends the prompt to
`accounts/fireworks/models/glm-5p3-flash` on Fireworks serverless, which is paid
per token. Both allow 16,384 output tokens and end in the same KHR3 build.
A failed request or build shows its error in a dialog.

## Mac setup

Run `zsh Start-Short32.command` from Jamit on Apple silicon. It installs the desktop and
model dependencies, checks Hub access, and tests the actual Local path with a door.
The test writes a successful build to `exports/mac-short32/door.glb`. Compilation
alone does not certify the dimensions. Local prompts use the C12 whole-document
JSON contract. Jamit converts valid output to an editable Python dictionary
assignment. The hosted model keeps its constructor prompt.

Manual setup follows.

Use an OpenGL 4.1 desktop, Apple MPS with bfloat16 support and Python 3.11.
The desktop and inference environments are separate, so an existing desktop
environment can be kept. Setup requires local package wheels or package access.

```sh
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
python3.11 -m venv .venv-model
.venv-model/bin/python -m pip install -r requirements-model.txt
```

The first Local prompt downloads **Qwen/Qwen3.5-2B** at revision
`15852e8c16360a2fea060d615a32b45270f8a8fc` and revision `76f4b274d6c82f2ebfc689359a1087f501d01893` of
`pifreak/jamit-c12-qwen35-2b-short32` into the Hugging Face cache. The adapter repo is
private, so sign in once with `.venv-model/bin/hf auth login`.

For Fireworks, put `FIREWORKS_API_KEY=fw_...` in a `.env` file next to
`Jamit.command`. The launcher loads it, and git ignores it.

Double-click **Jamit.command** or run `./Jamit.command` in Terminal. The launcher
includes Homebrew on PATH for Macs using an existing Node.js 22+ installation.
The editor and compiler work even without the model. The first Local prompt
starts the worker and loads the weights; later prompts reuse them until you quit.

## Desktop controls

- Drag to orbit, scroll to zoom, and click a moving body or use **Toggle joints** to preview its motion.
- Pick **Local** or **Fireworks**, describe a design and press **Enter** or click **Generate**. The button reads **Generating…** until the result or its error arrives. Try `Teakwood Finer Table`. Include dimensions in meters and the desired colors.
- Open **Tools → Python & CAD** (⌘K). Edit **Python** and use **Build Python** to recompile without inference. **Native CAD** and **Assembly** show the document and static geometry diagnostics. **Load returned Python** lets you replace an unsent draft after a background job. Failed builds keep the last good scene and export.
- **Pile mode** stacks successive builds. Turning it off keeps the latest build.
- **Export GLB** saves the newest artifact and its embedded KHR3 document in the authored pose.

## Checks

```sh
.venv/bin/python -m unittest -v
JAMIT_TEST_MPS=1 .venv/bin/python -m unittest -v test_desktop.Controls.test_real_generation
JAMIT_TEST_FIREWORKS=1 .venv/bin/python -m unittest -v test_desktop.Controls.test_real_fireworks_generation
```

The second command runs real Local generation and needs the model setup above.
The third makes one paid Fireworks request and needs `FIREWORKS_API_KEY`.
Controls are tested offscreen; these checks don't exercise OpenGL rendering.

## Legacy library and notebook (separate from the desktop)

Keep the CubicWave archive at `../CubicWave/khr3-documents.jsonl.gz`. Individual JSON files in `../CubicWave/khr3/` speed up lookup. To retrain the lexical ranker, run `.venv/bin/python tiny.py`.

For Kaggle, import `Jamit.ipynb`, attach the archive as private input, and enable package installation. The last cell writes `jamit.glb` for download. Regenerate the notebook with `.venv/bin/python notebook.py` after changing its embedded Python modules.

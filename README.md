# Jamit

Jamit is a Python desktop app for making and inspecting editable 3D CAD. Use Python 3.11 or newer and a desktop session with OpenGL 4.1 support.

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python app.py
```

## Desktop controls

- Drag to orbit, scroll to zoom, and click a moving body or use **Toggle joints** to preview its motion.
- Use a preset, describe an object, or select **Surprise**. The local library retrieves CAD and applies simple edits. Fireworks generates new Python CAD.
- **Pile mode** stacks successive creations with a drop animation. Turning it off keeps the latest creation. The purple portal is drawn on the 3D floor.
- Edit the **Python** tab and use **Build Python** to recompile. **Native CAD** and **Assembly** show the document and static geometry diagnostics. A build that completes while you edit preserves your draft.
- **Export GLB** saves the newest artifact and its embedded KHR3 document in the authored pose.

## Library and notebook

Keep the CubicWave archive at `../CubicWave/khr3-documents.jsonl.gz`. Individual JSON files in `../CubicWave/khr3/` speed up lookup. Cabinet, ball, and balloon work without the archive. To retrain the lexical ranker, run `.venv/bin/python tiny.py`.

For Kaggle, import `Jamit.ipynb`, attach the archive as private input, and enable package installation. The last cell writes `jamit.glb` for download. Regenerate the notebook with `.venv/bin/python notebook.py` after changing its embedded Python modules.

## Fireworks

Set `FIREWORKS_API_KEY` before launching. Select a quick pick, load the catalog, or type an exact model ID. **Settings** applies a token budget and reasoning effort to the selected model. Generate, presets, and Surprise send a paid prompt when a Fireworks model is selected.

The macOS authoring worker applies a deny-default sandbox before executing generated Python. Other Unix platforms use the limited constructor interpreter. KHR3 compilation uses its bundled compiler runtime.

Run `.venv/bin/python -m unittest -v` for offline checks.

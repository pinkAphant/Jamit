# Jamit

Run `.venv/bin/python app.py` from this folder and open http://127.0.0.1:8766/. On a fresh checkout, use Python 3.11+ and Node 22+, then run

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
npm ci
npm run build
.venv/bin/python tiny.py
.venv/bin/python app.py
```

Keep the converted CubicWave archive at `../CubicWave/khr3-documents.jsonl.gz`. Adjacent individual JSON files in `../CubicWave/khr3/` speed up lookup. The original data stays outside this project. Run `npm test` with the server running to check all four presets and hinge transforms. Rebuild after editing JS. Run `.venv/bin/python notebook.py` after rebuilding to refresh the notebook.

## Playground

Click a door, hood or tailgate to toggle it. Drag to orbit. Scroll to zoom. Pile mode keeps existing creations in the simulation as new ones drop in. Turning it off keeps the newest. Export saves only the latest GLB, in its authored pose. The viewer animates joint limits directly without solving collisions. Other GLB viewers may ignore Khronos physics extensions.

## Model

The logistic ranker learns six float32 weights on word and trigram matches between corrupted asset names and catalog names. The archive has 2,603 rows and 2,583 unique file stems. Evaluation holds out stems before creating queries and ranks against the full catalog. Synthetic name recovery does not measure freeform text understanding. Dimensions and joints come from the selected CAD. Paint edits, cabinet geometry and ball/balloon shortcuts are Python rules. The 24 bytes exclude the NumPy header, index, archive and runtime.

For Kaggle, import Jamit.ipynb, attach the converted .jsonl.gz archive as private input and enable internet for package installation. The final cell writes jamit.glb even if embedded scripts or WebGL are blocked. Review asset licenses before sharing.

## Fireworks

The full picker opens on launch over the local cabinet. Choose model reopens it. Use `?models=0` to start directly in the viewer. The top bar also offers one-click local, Shibugaki CAD, GLM and DeepSeek selection. The Python process reads FIREWORKS_API_KEY from its environment. It loads the catalog on demand. Suggested labels and ordering live in models.json. Search all listed models or enter an exact ID. Unverified deployments may reject chat or specific generation settings. Each page load begins locally. Selecting a model does not send a generation request. Generate, presets and the dice button send a prompt when a remote model is selected. Fireworks usage charges may apply. There are no automatic paid retries.

Settings leaves reasoning and max tokens unset until you choose them. Python & CAD exposes source, native documents and diagnostics. Build Python compiles locally. On macOS the authoring process loads math and khr3 before enabling a deny-default OS sandbox and executing source. Other platforms use the limited constructor interpreter. The compiler runs in a separate process. Local presets provide editable document literals.

Assembly reports static mesh findings and a sampled oriented-box motion check in the browser. A partial flag indicates a time or finding limit. Curves can produce false positives and sampling can miss collisions. Pile bodies use approximate boxes. Refreshing the page clears the scene.

Run `.venv/bin/python test_fireworks.py` and `node ui-test.mjs` for offline generation checks with the app running on 8766.

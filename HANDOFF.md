# Jamit engineering handoff

The supported entry point is `.venv/bin/python app.py`. See README.md for setup. The desktop app uses Qt widgets and native OpenGL. `desktop.py` owns controls and background build jobs, `desktop_scene.py` reads KHR3 geometry and joint frames, and `viewport.py` draws the scene and previews movement.

Fireworks uses `FIREWORKS_API_KEY` from the process environment. The model ID and settings are captured at submission. Successful builds expose editable Python, the native CAD document, static assembly diagnostics, and the authored GLB. Preserve user drafts when a background job completes. Keep the key out of logs and files.

KHR3 0.43.0 is pinned. The authoring path uses a macOS sandbox or a limited constructor interpreter. The separate compiler worker produces GLB and preserves CAD metadata. The viewer animates the exported joint limits. Pile mode stacks models using their bounds and a drop animation.

The archive lives in ../CubicWave. The ranker retrieves existing CAD by name. Jamit.ipynb trains the ranker and exports GLB for Kaggle. Run the Python unit tests with `.venv/bin/python -m unittest -v` and visually verify the desktop window when changing the renderer.

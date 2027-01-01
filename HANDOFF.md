# Jamit engineering handoff

The supported Mac entry point is `Jamit.command` (`.venv/bin/python app.py`).
See README.md for setup. `desktop.py` owns Qt controls and a serial background
job queue, `desktop_scene.py` reads KHR3 geometry and joint frames, and
`viewport.py` draws the scene and previews movement.

The desktop **Local / Fireworks** switch chooses the generator. Local prompts
go to `LocalModel.generate` in `local_model.py`. This starts
`.venv-model/bin/python -I` on first use, then uses JSON lines on pipes
to reuse one Qwen3.5-2B on MPS. The worker uses the pinned local tokenizer's
text chat template with thinking disabled and greedy decoding. No image
processor or library search is involved. The published KHR3 wheel
predates `jamit_cad`; keep the instruction and revision synchronized with
`khr3.train`. Only base mode adds shared constructor examples. The examples
can strongly bias the shape; this is not an evaluated or trained CAD model.
The optional `JAMIT_ADAPTER` path must be local and compatible. Never silently
fall back to the base when an adapter is requested.

Fireworks uses `FIREWORKS_API_KEY` from the process environment or a gitignored
`.env`. `fireworks_api.generate` always sends `max_tokens` 16000. Keep the key
out of logs, commits and UI text. Both generators still pass returned Python
through the bounded interpreter and isolated compiler.

`app.build` passes the returned text to the same bounded authoring path as
manual edits. `cad_build.py` accepts literal CAD data or `cad_source.interpret`
constructor programs; imports, functions and arbitrary Python are unsupported
even on macOS. Only normalized JSON crosses into the isolated, time-limited
`cad_worker.py` compiler. The GLB carries the source, model label, assembly
diagnostics and KHR3 0.43.0 document. Generation settings also record revision,
adapter name (or null), token count and device. Don't replace an outstanding
draft or discard a valid scene on a failed generation.

See the README for offline unit tests and the opt-in real MPS test. Verify the
OpenGL window separately for renderer changes. Legacy notebook and Gradio
retrieval utilities are not part of the desktop workflow.

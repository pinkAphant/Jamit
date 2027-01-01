# Jamit engineering handoff

The supported Mac entry point is `Jamit.command` (`.venv/bin/python app.py`).
See README.md for setup. `desktop.py` owns Qt controls and a serial background
job queue, `desktop_scene.py` reads KHR3 geometry and joint frames, and
`viewport.py` draws the scene and previews movement.

The Local | Fireworks switch in `desktop.py` picks the model for each prompt.
Both models return `{source, tokens, truncated}` and go through `app.build`.

`LocalModel` in `local_model.py` starts `.venv-model/bin/python -I` on first use,
then uses JSON lines on pipes to reuse one Qwen3.5-2B plus the
`pifreak/kolmo-cad-adapter` LoRA on MPS, both fetched with `snapshot_download`.
It sends the `jamit_cad` instruction alone, as in training, with thinking
disabled and greedy decoding up to 16,384 tokens. The published KHR3 wheel
predates `jamit_cad`; keep the instruction and revision synchronized with
`khr3.train`.

`FireworksModel` in `fireworks.py` posts one chat completion to
`accounts/fireworks/models/glm-5p3-flash` with the same instruction plus the
constructor examples in `BASE_GUIDE`, because that model was not trained on
`jamit_cad`. It reads `FIREWORKS_API_KEY` from the environment and reports
HTTP errors with Fireworks' own response body.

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

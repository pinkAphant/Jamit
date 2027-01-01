# CubicWave to KHR3

Run from the Jamit root with sibling CubicWave, AI, khr3 and khr3-dataset directories. Build the KHR3 workspaces first. Use the local trusted sources only. Program tracing and Blender export execute Python. The AST screen catches some accidental I/O and runaway loops but offers no security isolation.

Use a fresh exports/catalog directory for a clean build. Incremental passes must keep previous *checked.jsonl files and give new passes distinct output names. Stop if any command fails.

    python conversion/inventory.py
    ../CubicWave/.venv-train-cu128/Scripts/python conversion/trace_catalog.py
    node conversion/validate.mjs pending checked
    python conversion/cabins.py
    node conversion/validate.mjs cabins cabinchecked
    ../CubicWave/.venv-sand3d/Scripts/python conversion/native.py 0 1
    node conversion/meshes.mjs
    python conversion/existing.py
    node conversion/validate.mjs existing existingcheck
    python conversion/rebuild.py
    node conversion/validate.mjs rebuilds replacements
    python conversion/bounds.py
    python conversion/report.py --pack
    python conversion/integrity.py
    python conversion/kaggle.py

Use Python with NumPy and Pillow for bounds.py. For parallel Blender runs use worker indices 0 through N-1 and the same worker count N. Keep the checked file set fixed until all workers finish.

## Reading the local results

- index.jsonl maps each ID to glb/<sha256>.glb. Multiple IDs may share one program. The C12 count includes paired training IDs, c12_ prefixes and embedded _c12_ names.
- cad means the CAD compiler and embedded document round trip passed. Four cabin documents were built from incomplete sketches and carry reauthored_cabin. Check approximations before using geometry as a reference.
- native means a mesh export from the Sand3D Blender environment. prior means a previously generated, validated GLB matched by exact stem. Neither enters the Python CAD corpus.
- rebuild labels original, block-style interpretations of incomplete work orders. verified.jsonl contains measured bounds, triangle counts and joint counts for those assets. The dimensions are ordered width, depth, height in millimetres. The rebuilds are simplified and omit fine detail. Other assets did not receive those extra checks.
- failed.jsonl retains failed source variants even when an alternate asset covers the ID. unresolved.jsonl records gaps. existingcheck.jsonl covers the previous train, validation, bridge, lowered and converted CAD inputs. These groups overlap.
- report.json and integrity.json here are snapshots. The local results include editable.jsonl.gz, catalog-kaggle.zip and Catalog.ipynb. The standalone supervised split groups identical body JSON. Names supply the prompts. Related variants may cross splits. Keep the separate C12 training archive independent to avoid data leakage.

Jamit uses the catalog automatically when present. Set JAMIT_DATA to use a specific JSONL library. Run run_gradio.ps1 in the local Windows layout. The optional vision model and retrieval weights live under AI. The training and python_data directories preserve the scripts used from AI/kolmo-lab and AI/khr3-conversion respectively. Run copies from those locations with the local inputs. The earlier two failures described in python_data were fixed by the notch repair in validate.mjs.

This validates file structure and geometry presence. Visual similarity, gameplay, collision accuracy and joint dynamics need separate review. Sand3D follower linkage is preserved as metadata and requires consumer support.

## Render audit and cross-view retrieval

After building the catalog, run the following in order from Jamit. Use Python with Pillow and NumPy except for the CUDA training command. The packer and local launcher verify the same trainer SHA-256. On a fresh install they read commit e1c6a69 from the sibling khr3 Git repository, independent of its checked-out branch.

    python conversion/audit.py
    python conversion/filter.py
    ../CubicWave/.venv-train-cu128/Scripts/python conversion/pilot.py
    python conversion/pack_views.py

The audit rasterizes two synthetic views per GLB, measures visible triangle bounds and counts triangles. The filter rejects ground offsets over 1 mm, dimensions below 0.1 mm, low-contrast views, over 1% degenerate triangles, marked approximations and mesh-only files. Wishlist checks use the ordered axes, 1% or 1 mm dimensional tolerance (whichever is larger), the order's triangle budget and joint names. These conservative checks can exclude intentionally offset or wall-mounted objects. They do not check internal gaps, door clearance, joint motion or collision quality. A shape fingerprint hashes the sorted triangle vertex multiset after translation and rounding to 0.01 mm. It ignores color and winding. Similar shapes with different tessellation may remain.

Read exports/catalog/review.jsonl for per-ID flags and audit.jsonl for measurements. Flags overlap. The first passing ID per fingerprint supplies two image prompts and one name prompt for clean/clean-kaggle.zip. The split is by shape. Training code skips examples exceeding its token limit. The notebook requires a GPU, Internet and access to the chosen base model.

The local pilot learns a 128-dimensional embedding on paired views. It evaluates the second view of held-out shapes against a gallery containing the first view of every shape, including those held out. Jamit loads clean/retrieval.pt, pairs.npy and selected.jsonl together for image lookup. Keep the three files from the same run. Real photographs and unseen objects require separate evaluation. The retrieval model returns existing geometry and supports text color edits.

## Static image reconstruction pilot

From the Jamit root after the retrieval pilot, use the CUDA Python environment for training and scoring. The export step needs NumPy. The adjacent KHR3 workspaces must be built.

    ../CubicWave/.venv-train-cu128/Scripts/python box_model.py
    python box_cad.py
    node conversion/validate.mjs box-pilot/documents box-pilot/checked
    ../CubicWave/.venv-train-cu128/Scripts/python -m conversion.check_boxes

The model uses the first synthetic camera angle, a 64 pixel input and a 24 cubed occupancy grid. It learns static, single-body assemblies with up to 32 axis-aligned source boxes. It reuses the retrieval encoder as initialization. Each predicted cell is covered once by the exported cuboids. The output can use more boxes than the input. Jamit loads exports/catalog/box-pilot/box.pt and offers Generate geometry from image in CubicWave Python. Supply the desired longest dimension in meters.

Read box-metrics.json for the local run. The normalized metric fits the three axes independently. The stricter metric retains predicted proportions, with both objects floor aligned and scaled to the same longest side on a 64 cubed grid. The novel subset excludes held-out targets whose normalized occupancy matches a training grid. This is an experimental single-view model. It has no learned absolute scale, materials or articulation.

## Local Qwen3.5 pilot on Windows

The local launcher runs a Python 3.12 environment under exports/catalog/local-q35/env. It imports CUDA PyTorch from the sibling CubicWave environment. The system Python can be CPU-only. In the tested RTX 4070 SUPER setup, the inherited packages included torch 2.11.0+cu128, peft 0.22.0 and accelerate 1.16.0. The local environment had transformers 5.27.1, Pillow 13.0.0, triton-windows 3.7.1.post27 and flash-linear-attention 0.6.2. The latter two were installed separately after a missing Triton import. To reproduce that step from Jamit after environment creation, use

    uv pip install --python exports/catalog/local-q35/env/Scripts/python.exe triton-windows==3.7.1.post27 flash-linear-attention==0.6.2

The reduced GPU test uses a real image and target with random weights. Look for step lines and the final kolmo-adapter/run.json in the timestamped directory to distinguish actual training from setup.

The Gradio Python editor accepts a cad dictionary assignment, the bounded constructor language ending in cad = document(...), and the three-line training wrapper defining doc and glb. The editor reads the wrapper as data and compiles the resulting document. Exported scripts use a normalized dictionary.

### Completed Qwen3.5-2B pilot

[q35-pilot.json](q35-pilot.json) records the pinned base revision, loss measurements, skip counts and adapter SHA-256. The 32 optimizer steps used 86 image examples and 42 text examples. The 2,048-token limit excluded 96 image and 30 text examples. Each logged step loss describes the last example in the accumulation window.

The trainer evaluated one eligible validation example per task before and after training. Text loss fell from 0.763 to 0.324 and image loss from 0.759 to 0.342. These two examples cannot establish generalization. The adapter remains local. The next evaluation should compare the base and adapter on the same held-out prompts, measuring compilation, dimensions, joint correctness and geometry overlap.

### Adversarial review of the 32-step pilot

Run `python conversion/check_pairs.py` to audit the existing clean catalog without training. Packing runs the same check. It requires one text example and two views with identical supervision for every selected geometry. It rejects exact cross-split matches in geometry IDs, image bytes, target strings or text prompts. The shared generic reconstruction prompt is intentional.

The original catalog passed with 5,207 training and 572 validation geometries. Four training image hashes each map to different targets. Inspect or exclude those ambiguous views before scaling. The 1,144 validation images were distinct. Exact hashes cannot rule out near duplicates, shared asset families or visually equivalent renders.

Replaying the pinned processor with shuffle seed 97 and a 2,048-token cap showed that 128 of the first 254 training rows fit, representing 125 geometries. The skipped rows comprised 96 of 182 image rows and 30 of 72 text rows. This sample cannot establish full-catalog coverage. Both validation tasks selected the same geometry. The two loss drops therefore measure one asset. Evaluate separate asset families and include overlength counts per task before comparing generated CAD.

The pilot used Python documents with compile_glb. The separate jamit_cad task expects compact constructors ending in cad = document(...). The pilot provides no evidence of performance on that task. The preparation script on the KHR3 cursor/jamit-cad-data-5265 branch requires khr3-index.csv and khr3-documents.jsonl.gz at the CubicWave root. Neither was available during this review. Its threshold checks count training rows after typo augmentation and do not require a nonempty validation set.

### Local generation check

Run `conversion/eval_q35.py RUN_DIRECTORY` with the local Qwen environment. Use `--references-only` for a CPU compiler check, or `--wait-pid TRAINER_PID` to wait for a running training process to release the GPU. This uses the built sibling khr3 checkout. The final adapter takes priority over the latest intermediate checkpoint. The report records which one ran.

The evaluation compares greedy base and LoRA generations for two validation assets, a C12 triangular infill and a hinged door, with separate text and image prompts. Each generation has a 2,048-token limit. Jamit parses the generated text as data and compiles accepted documents. Inspect `paired-eval/results.json`, raw text and GLBs together. Reference GLBs are labeled separately. A size match allows 1% or 1 mm per axis, whichever is larger. Joint equality compares declared joint metadata. Neither check proves clearance or hinge motion. This is a two-asset smoke test.

The private Kaggle pilot requests NvidiaTeslaT4 explicitly. The CUDA startup probe still checks whether Kaggle actually provided GPU access.

### 16K door continuation and C12 dataset

Use the pilot environment, built khr3 sibling checkout, cached pinned Qwen3.5-2B model and existing exports/catalog/clean splits. From the Jamit root in PowerShell run the following commands independently.

    python conversion/local_q35.py --c12-data
    python conversion/local_q35.py --probe-16k
    python conversion/local_q35.py --doors-from exports/catalog/local-q35/20261231-234943/kolmo-adapter

The first command writes JSON chat pairs, an HF dataset card, split totals and token tables under exports/catalog/c12-parts. The tables measure the original Python and image examples. Compact tasks cover whole documents, fragments and joint recovery. For large assets pass ordered fragment rows from one group to c12_tasks.reconstruct, excluding joint exercises. The builder verifies exact document recovery and keeps validation groups separate.

The probe extends a real image example with synthetic tokens for a single disposable optimizer step. The door run uses only real examples with the original Python targets and photos. It continues adapter weights with fresh AdamW state for one epoch, four independent unpadded examples per update, and refuses overlength rows. It saves adapters every 16 updates and a final kolmo-adapter in a new doors-* directory. The optional --nf4 flag requires bitsandbytes. Long runs use fused CUDA attention and the pilot Qwen architecture. The existing 2K pilot command is unchanged.

From the same environment, compare held-out likelihood and generated geometry independently. Set RUN to the new doors-* directory and use the paths below.

    $env:HF_HOME = 'D:/AI/caches/huggingface'
    $env:HF_HUB_OFFLINE = '1'
    $python = 'exports/catalog/local-q35/env/Scripts/python.exe'
    & $python conversion/door_holdout.py $RUN
    & $python conversion/eval_q35.py $RUN --adapter-only --door-only --limit 4096

Likelihood uses teacher forcing. The generation check measures one held-out design and writes raw outputs, compilation results, dimensions and joint comparisons. Keep generated data, adapter weights and per-machine logs outside Git.

### Compact JSON continuation and audit

Use the local pilot environment and the cached model configured above. These helpers run offline with HF_HUB_OFFLINE set to 1.

    & $python conversion/check_compact.py
    & $python conversion/replay_q35.py exports/catalog/local-q35/20261231-234943
    python conversion/local_q35.py --c12-from exports/catalog/local-q35/20261231-234943/kolmo-adapter --c12-steps 1

The first command verifies every training chat boundary and exact token count. The second reconstructs the original pilot shuffle and compares totals to the run receipt. The third starts a separate JSON adapter experiment. Omit --c12-steps for all 2,700 training chats. Keep this checkpoint separate from the Python-output adapter used in the door evaluation.

Tracked [results](results) include the per-skin and per-split counts, the initial synthetic stress probe, the completed door continuation and the held-out teacher-forcing comparison. The probe preceded the fix for retained attention tensors. The new adapter saw 870,016 tokens and 84 training designs. Mean answer negative log likelihood decreased on all eight held-out hinged designs, across eight text and sixteen image prompts. The three prompts per design share a target. This metric measures token prediction given the reference prefix. Generated geometry requires separate checks.

### C12 prompt robustness

The optional comparison uses your sibling Waterbear checkout. Run the forwarding check first. It fails if a system message varies within a matched arm or the proxy changes any unexpected user text. The experiment requires a proxy with uniform context insertion. Source fingerprints in the report identify the tested local versions.

    & $python conversion/waterbear_c12.py $RUN --check
    & $python conversion/waterbear_c12.py $RUN

For each held-out hinged design, use clean spelling and two simultaneous keyboard errors in nontechnical words. Compare direct input, the repaired user message alone, and full forwarding. This preserves technical identifiers and dimensions. The repair changes M0del to model and leaves edtiable unchanged. The comparison therefore includes a case change. Measure the same reference tokens in all six conditions. Lower mean negative log likelihood indicates better prediction given the answer prefix. Report differences per design before averaging. Eight designs with one edit pattern cannot establish broad robustness or user experience.

The two adapter-door JSON files in results are raw model-produced CAD documents. Their claimed metadata is unverified. The measured dimensions and joint checks in door-generation.json come from recompiling and reading the GLBs. Both samples compile with hinges, but neither matches the reference envelope or pivot.

### Evaluate a complete C12 JSON run

Use the same environment as the long-context trainer. Set $RUN to the new c12-* directory and run the following from the Jamit root.

    & $python conversion/eval_compact.py $RUN
    & $python conversion/generate_compact.py $RUN 'Model c12 ct bay rowhouse door 1000x2200 as editable CAD.' "$RUN/rowhouse"

Evaluation checks the recorded updates against the train split by group, task and sequence length. It compares parent and trained answer loss on the same held-out tokens, averaging within each design first. See validation.json for the summary and validation.jsonl for individual results. Partial runs fail the coverage check.

Generation takes a text brief and a fresh output directory. Inspect raw.txt even if parsing fails. Successful compilation writes document.json, asset.glb and measurements.json. Compare measured dimensions and hinge data with the intended design. A successful round trip alone does not establish accuracy.

### Joint generation results

Run the following in the same environment to generate held-out joints from the supplied body geometry, joint type and design brief.

    & $python conversion/eval_compact_joints.py $RUN

[The 675-step run](results/c12-675.json) produced 74 parseable joint objects, including 54 exact matches across 74 tasks drawn from 41 designs. The prompt supplies the joint type. Exact matching checks the entire decoded object including the anchor. This check does not simulate motion.

The three separate whole-asset generation attempts all exhausted their token budgets with incomplete JSON. They involved two assets, a rowhouse door with two different prompts and a triangular bleacher infill. The strong reference-prefix loss results did not carry over to free generation on these examples.

### Short-document experiment and private publishing

Run from Jamit with the pilot environment above. Set $RUN to the 675-update run. The continuation writes to a new directory and leaves the parent untouched.

    & $python conversion/long_q35.py --c12-from "$RUN/kolmo-adapter" --short-documents
    & $python conversion/budget_decode.py $RUN "$RUN/free" --free
    & $python conversion/budget_decode.py $RUN "$RUN/bounded"

The bounded experiment supplies a door body header and limits the number of solids. The free experiment uses greedy decoding. See [matched results](results/c12-short.json) for the three development prompts. With the same 1,800-token limit, the parent compiled zero and the continuation compiled two. One hinge matched. Neither door met all target dimensions. This small set informed training choices and is unsuitable for a generalization claim.

The following publisher targets the two recorded local runs and original C12 export. It requires the pifreak HF account, checks repository privacy and compares uploaded files against fresh downloads. Run the check first to see exactly which repositories are staged.

    python conversion/publish_c12.py --check
    python conversion/publish_c12.py

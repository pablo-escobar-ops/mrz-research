# Testing and validation

How the code is verified, what each check covers, and a dated log of every validation that is
not a unit test (measurements on real data, performance investigations, Colab runs).

## Quality gates

Every pull request and every push to `main` runs CI (`.github/workflows/ci.yml`). A change is
merged only when CI is green.

| Gate | Command | Where |
|---|---|---|
| Pre-commit hooks: ruff check + format, nbstripout, YAML, whitespace, files ≤ 1 MB, nothing under `data/` or `runs/` | `pre-commit run --all-files` | CI `lint` job, and locally after `pre-commit install` |
| Static types (`--strict` for `core`, `eval`, `geometry`) | `mypy` | CI `test` job, Python 3.10 and 3.13 |
| Test suite (CPU, no datasets) | `pytest -ra` | CI `test` job, Python 3.10 and 3.13 |
| Data validations (real datasets, marker `data`) | `MRZ_DATA_ROOT=<data> pytest -m data` | locally, where the datasets exist (skipped in CI) |

Tool versions are pinned (`ruff==0.17.1`, `mypy==2.4.0` in `pyproject.toml`, the same ruff in
`.pre-commit-config.yaml`), because formatting and type-check results depend on them. CI
uploads its JUnit report and the exact `pip freeze` of each Python version as artefacts.

Local commands (Git Bash, see CLAUDE.md):

```bash
pip install -e ".[dev,train,export]"
pre-commit install          # once: hooks on every commit
ruff format . && ruff check . && mypy && pytest -q
pytest -m "not slow" -q     # quick loop (skips model forward/backward and export)
```

## Test suite

336 tests (2026-10-29). Markers (`pyproject.toml`): `slow` (model forward/backward, ONNX
export; 18 tests), `gpu` (needs CUDA; skipped in CI), `data` (needs downloaded datasets;
skipped when absent).

| Area | Tests | What is verified |
|---|---|---|
| `core` | 28 | ICAO 9303 alphabet, layouts, 7-3-1 check digits (ICAO specimens, mutation tests), lenient parsing |
| `eval` | 24 | CER, PCR, line/full-MRZ accuracy, per-document means, mask IoU, oriented-box P/R/F1, Wilcoxon + BH, cluster bootstrap, paper reference tables: all against hand-computed values |
| `geometry` | 30 | quad ordering (any order, tilted, upside down), block extraction incl. sub-pixel corners on rounded masks, line splitting (TD3 / TD1, rotated, blank fallback, forced line count), rectification |
| `data` | 29 | dataset adapters on synthetic fixtures, manifests and splits (no leakage by document), EXIF-aware image sizes, reduced-scale JPEG decoding, FTP helpers |
| `synth` | 13 | Syn-MRZ content validity and rendering (rendering tests skip without the OCR-B fonts) |
| `ocr` | 68 | CTC codec, preprocessing, crop cache, datasets, model shapes, train/resume, evaluation protocol; regex → DFA compiler (agreement with `re`, ICAO specimens, OCR-error rejection), WFST decoder (greedy equivalence, bias fixes O/0, bias strength, hard constraint, pruning limits), regex-bias experiment harness |
| `detect` | 29 | letterbox geometry, augmentation keeps image and mask aligned, losses, cache build / `ensure_cache`, models, train/resume |
| `pipeline` | 26 | candidate rule with scripted backends (fallback, line-count retry, 180° retry, batching, threading), E2E scoring (hand-computed), paired tests, benchmark helpers, QA rendering |
| `export` | 7 | ONNX export of all three architectures with PyTorch parity, static/dynamic batch, INT8 round trip, CPU batch default, latency helpers |
| `utils` | 20 | config loading, checkpoints, run directories and provenance (sessions, freeze, dirty patch, input history), git info from any working directory |
| `test_notebooks.py` | 28 | every notebook: no committed outputs, bootstrap cell verbatim, code parses, no functions/classes defined in notebooks |
| `private` | 30 | localization details + example gallery; leak scan names whole-word only with kind + line in hits; export skipped without onnx; dataset collection (MRZ string → lines, document identity, labels + images over a fake S3: three JSON shapes, defects counted, resume), stable per-document split, `split` column checks; intake (validation reasons, document split, nested subsets, too few documents), localization (annotated / aligned / failed), leak scan (lines, numbers, names, ids, file names; whole numbers only), bundle build + verify + tamper, shipped configs, run names per data selection, notebook-09 figures (every figure renders and saves, breakdown by format / field / change against hand-computed values, verdict wording, TensorBoard curves) |
| `validation` (`data`) | 1 | V6 below, on real MIDV-LAIT frames |

## Validation log

Checks done on real data or real hardware, outside the unit tests. Each entry: what was
checked, how, the result, and whether it is repeatable from the repository. Ad-hoc scripts are
described well enough to redo; anything that guards a claim in the docs is (or will become) a
`data`-marked test.

| # | Date | What | Method | Result | Repeatable |
|---|---|---|---|---|---|
| V1 | 2026-10-25 | MIDV-2020 photo annotations are in the EXIF-oriented frame | Streamed `photo/aze_passport/10.jpg` (stored 4032×2268, EXIF orientation 6) and its VIA annotation from the FTP; drew `doc_quad` on the raw and the oriented decode | Quad fits the passport only in the oriented frame → `image_size` must apply EXIF (fix `dad2f58`) | Unit tests for EXIF sizes and decoding; the overlay is a one-off |
| V2 | 2026-10-25 | ONNX export of SVTRv2-T, MobileNetV3 U-Net, DINOv2-S | Exported random-init models with the TorchScript and the dynamo exporters; compared ONNX Runtime with PyTorch | Both work; max \|Δ\| ≤ 2.5e-6. TorchScript exporter chosen (no extra dependency) | `tests/export` (parity on all three) |
| V3 | 2026-10-25 | Where SVTRv2-T spends its time | ONNX Runtime profiling, 1 thread, 48×1024 | MatMul 62%, Softmax 22%: global attention over 1,536 tokens in stage 2 | One-off |
| V4 | 2026-10-25 | ONNX Runtime transformer fusion | `onnxruntime.transformers.optimizer` on SVTRv2-T and DINOv2-S | No attention pattern matched, no speed-up → not used | One-off |
| V5 | 2026-10-25 | INT8 on desktop CPU (4 threads) | Dynamic (MatMul/Gemm) vs static QDQ quantization | Dynamic: OCR −10%, DINOv2 −25%, U-Net 0%; static QDQ slower on x86 → dynamic chosen (DEVIATIONS #28) | One-off; INT8 accuracy is measured by notebook 06 |
| V6 | 2026-10-25 | Geometry stage on real frames (Phase 7 exit) | Oracle masks (GT block rasterised at mask resolution) → block → line split on all 657 e2e-usable MIDV-LAIT images | Line count 657/657 (quad path), 635/657 (rotated box). Ink-height / GT-height 0.865 → `height_scale` 1.15 → 0.986. Median centre offset −0.02 line heights after corner refinement | **Yes:** `tests/validation/test_oracle_geometry.py` (`-m data`, 16 s) |
| V7 | 2026-10-25 | Pipeline crops vs ground-truth crops | Oracle-mask E2E on every 4th MIDV-LAIT image (165) with the zero-shot OpenOCR SVTRv2-T | Line accuracy 52.4% (same model on GT crops: 45.4%); rotated-box fallback +4.2 pt full MRZ | One-off (needs the OpenOCR weights) |
| V8 | 2026-10-25 | PyTorch ↔ ONNX parity on real lines | 34 real MIDV-LAIT line crops, zero-shot SVTRv2-T | fp32 max \|Δp\| 5.7e-5, 100% identical decodes; dynamic INT8 85% | Repeated with trained models by notebook 06 section 5 |
| V9 | 2026-10-25 | Letterbox cost on 8 MP frames | `INTER_AREA` vs two-step / `pyrDown` / linear, 1 thread | `INTER_AREA` 12.8 ms; a 63 ms reading was thread contention → no change | One-off |
| V10 | 2026-10-25 | Notebook 06 end to end | All code cells executed locally on MIDV-LAIT subsets with stand-in models (random detectors, zero-shot OCR) | All cells ran; tables well-formed; fp32 parity exact | One-off; notebook hygiene is in `tests/test_notebooks.py` |
| V11 | 2026-10-26 | Notebook 06 kernel crash | Peak RSS of ONNX Runtime CPU inference vs batch size | OCR batch 40: +13.7 GB (VM has 12.7 GB). Batch 1: +0.9 GB and faster (323 vs 533 ms/line) → CPU default batch 1 | `tests/export` (CPU default); measurement one-off |
| V12 | 2026-10-26 | Reduced-scale JPEG decoding for the detector cache | 60 MIDV-LAIT frames, full decode + resize vs `IMREAD_REDUCED_*` | 7.6 vs 29.5 ms/image, mean difference 0.4 grey levels, EXIF kept | Unit tests (`read_bgr_reduced`) |
| V13 | 2026-10-26 | `ensure_cache` on real 4K frames | Built a MIDV-LAIT cache slice (every 5th record) | 136/136 usable frames cached, size check passed | Unit test (`ensure_cache` round trip); real-data check one-off |
| V14 | 2026-10-26 | Notebook 06 results are internally consistent | Cross-checked against notebooks 03/05 outputs: test-set sizes, checkpoints, detector metrics, worst-case panels | Legit; found the TD3 → 3-line split failure (→ DEVIATIONS #29) and the `_nogit` run names | Results in `docs/RESULTS.md` |
| V15 | 2026-10-26 | Regex biasing on real posteriors | Zero-shot OpenOCR SVTRv2-T on 658 MIDV-LAIT lines (every 2nd e2e-usable image, oracle masks), posteriors cached, greedy vs WFST decoding | All 1,360 LAIT ground-truth lines match their position grammar. Greedy 47.26% line acc / 6.59% CER; regex-biased 58.05% / 5.85% (alpha −2) — +10.8 pt line accuracy, −11% CER; saturated from alpha −0.25. A `ln 37` background collapsed to 2.13% (deletion penalty) → background cost 0, which reproduces greedy exactly. Pruning beam 10/32/8: 15 ms/line (5× faster) for −0.3 pt | Decoder and grammar unit tests; the real-data numbers are one-off (zero-shot model, not the deployed one) |
| V16 | 2026-10-26 | Notebook 07 end to end | All code cells executed locally: MIDV-LAIT crop cache built for real and reused as stand-in for MIDV-2020 val / MIDV-500, zero-shot OCR and random detector as stand-in runs, trimmed set sizes | All cells ran. Grammar coverage 100% (1,314 LAIT lines). On 160 LAIT test lines the bias fixed 4 lines and broke none; `D->0` confusions vanished, `<->E` (filler vs letter inside a name) stayed: the grammar only fixes confusions across character classes. Python decoder ~25 ms/line. Stand-in tables are not results | One-off; notebook hygiene in `tests/test_notebooks.py` |

| V17 | 2026-10-26 | On-prem bundle end to end | Built a real bundle zip from a commit (36 MB), unpacked it, ran `verify_bundle.py` (181 files, 0 problems) and every `python -m mrz.private` step from the unpacked bundle with MIDV-LAIT as stand-in company data (170 images, 34 documents, half with MRZ corners, one invalid row), stand-in models, tiny CPU step counts | Intake 170/171 rows (invalid row counted by reason), document split 24/5/5, subset 0.5 → 12 training documents; annotated images localized, crops + detector cache built; recognizer and detector fine-tuned from the shipped checkpoints; benchmark tables and paired tests; ONNX parity 22/22 lines. Leak scan passed after every step, and failed (naming only the file) when an MRZ line was injected into `report/`. Found and fixed: runs inside a bundle had no commit (`_nogit`) → `git_info` falls back to the bundle manifest | Unit tests `tests/private` (intake, localization, leak scan, bundle build/verify/tamper, configs); the full run is one-off |
| V18 | 2026-10-27 | On-prem notebook 09 end to end | Executed every cell headless (nbclient) from the V17 dry-run bundle with its dry-run config (MIDV-LAIT stand-in data, stand-in models, CPU), the failure gallery on (public data); every figure also rendered on 657 synthetic MIDV-LAIT predictions with injected character errors (realistic accuracies) and inspected | All 13 code cells ran (14 min); 8 aggregate figures written to `report/figures/`, leak scan passed after every step. Found and fixed: (1) a fractional `finetune_subset` gave run names with a dot (`subset0.5`), which `resolve_checkpoint` took for a file path, so `benchmark` and `export` failed for any subset < 1 → names use `0p5`; (2) the failure gallery hid surplus predicted lines (3 read for a 2-line MRZ) → it lists every line on both sides; (3) figure fixes from inspection (split order, outcome colours distinct from system colours, single-category bars, label collisions). Dry-run accuracies are meaningless (stand-in detector) | `tests/private/test_plots.py` (figures, breakdown, verdict, TensorBoard curves), run-name test in `test_intake_report.py`; the notebook run is one-off |
| V19 | 2026-10-27 | Dataset collection (notebook 09 section 2) against a real S3 API | Local S3 server (moto 5.2.4, boto3 1.43) loaded like StorageGRID + MinIO: 61 label files in `analytics/extractions/staging/d=2026-10-0{1,2,3}/` (a JSON array, JSON Lines and single-object files) built from 136 MIDV-LAIT frames (4 per passport, 34 passports), with defects (record without fields, 30-character MRZ, an image relabelled a day later, a label whose image is missing); images under `images/uploads/<image_id>`. Notebook 09 sections 1-4 executed twice (nbclient), credentials from the environment | Run 1: 140 records → 137 labels, the 3 defects counted by reason; **34 documents recovered from the MRZ alone** (= the true passport count); 136 images downloaded, 1 "not found in the bucket"; CSV split 26 / 5 / 3 documents, honoured by intake. Run 2: 0 label files and 0 images fetched again, identical CSV. Also found: a sample of only 6 passports stops intake with the empty-split error (as intended) | `tests/private/test_collect.py` (fake S3 client); the moto run is one-off |
| V20 | 2026-10-29 | Review tool in a real browser | Served `mrz.private.annotator` with 5 synthetic ICAO-specimen pages (TD3 and TD1, rotated / perspective, one wrong label check digit; stub models returning the true text with one misread character) and drove headless Chrome 155 over the DevTools protocol: keyboard only, then screenshots in light and dark appearance | Every flow did what it should and the page threw no exception: `E` jumps to the first difference (line 2, column 21), overwrite typing and Ctrl+Z, `↵` saves as done and advances, `D` + 4 clicks draws the block, `C`/`⇧→`/`R` select, nudge and turn it, `F` flags, `X` `2` excludes as unreadable; `annotations.jsonl` held exactly these three reviews. Found and fixed: a block turned the wrong way gave a line crop taller than the panel (crops capped), placeholder text inherited the character-grid spacing, saved corners carried 13 decimals (rounded to 0.01 px) | `tests/private/test_annotator.py` (checks and positions, preview with the pipeline's splitter, proposals, saving, HTTP token / Host checks), `tests/private/test_annotations.py` (store, overlay, document-id re-derivation, intake); the browser run is one-off |
| V21 | 2026-10-29 | Localization example gallery (notebook 09 section 5.1) | `prepare` re-run in the V17 dry-run bundle (MIDV-LAIT stand-in data, stand-in models), then `localization_gallery` rendered for both outcomes and inspected | 110 images: 55 annotated (lines on the MRZ text in the zoom), 55 not located, all "best reading too far from the label" (the stand-in recognizer reads nothing), each shown with its rejected candidate and truth vs reading. `prepare.json` now counts failures by reason | `tests/private/test_localize_bundle.py` (outcome details, round trip, gallery); the render is one-off |
| V22 | 2026-11-04 | Review tool: degenerate block (sliver) from the model or a drag | Reproduced offline with a 4000 x 1 px block: `rectify` gives a 255,949 px wide line crop, and JPEG encoding of the preview crop fails past 65,500 px (`ValueError: JPEG encoding failed`), so the preview broke whenever the detector proposed a thin block. No baseline checkpoints locally, so the real-model path is not run | Blocks whose lines are wider than 80 times their height (`MAX_LINE_ASPECT`; real lines are about 20-30) are refused by `preview` (HTTP 400, "too thin") and skipped as proposals by `suggest` | `tests/private/test_annotator.py` (`test_preview_refuses_a_sliver_block`, `test_suggest_skips_slivers_instead_of_cropping_them`) |
| V23 | 2026-11-04 | Review tool: memory and thread growth with the real PyTorch backend | Reported: Chrome crashed and Python raised `not enough memory` after 10-20 labels (cache set to 2). Reproduced without checkpoints: a small torch conv net called from a fresh thread per call (what `ThreadingHTTPServer` does per request) leaves ~19 OpenMP worker threads and ~2 MB behind per call: 1,934 threads / 592 MB after 100 calls, 5,734 / 1,007 MB after 300 (torch 2.14.1 CPU, Windows, 12 cores); the same calls on one thread stay at 34 threads / 357 MB. Also driven in the browser pane (stub models, 60 images of 27 MP, 30 saves with previews): the tab plateaus at ~860 MB, no growth, so the page does not leak | All model calls now run on one long-lived inference thread (`Annotator._infer`, replacing the lock). Through the annotator with a torch recognizer and 300 previews from fresh threads: 64 threads / 315 MB flat, against 5,745 threads / 989 MB before. Not run with the real checkpoints | `tests/private/test_annotator.py::test_model_calls_run_on_one_long_lived_thread`; the measurements are one-off |
| V24 | 2026-11-04 | Review tool: separate detector for proposals (`annotate.detector`) | Resolution checked against a fake runs folder: `baseline` (default) returns `models.detector`; `finetuned` returns the best checkpoint of this run's detector fine-tune and raises (no silent fallback) when there is none; a path is resolved against the runs folder; `models.detector`, used by `prepare` and the benchmark baseline, is never touched. Not run with a real fine-tuned checkpoint | `annotate_detector` picks the checkpoint for the tool only | `tests/private/test_annotate_detector.py` |

### Pending

- Build the bundle (notebook 08), run it on the company machine, record `report/` in RESULTS.

- Run notebook 07 on Colab: regex biasing with the deployed recognizer (DEVIATIONS #30).
- Measure the line-count retry (DEVIATIONS #29): notebook 06 sections 1 and 3.
- Notebook 03's crop-level test with the corrected protocol (DEVIATIONS #23) has never run.
- INT8 OCR on the full test sets (the 449-image subset cannot resolve 1–2 point differences).
- On-device latency and memory (Phase 9).

## Adding to this document

- New behaviour comes with unit tests in the mirrored `tests/` folder (CLAUDE.md, coding
  standards). Update the table above when an area changes substantially.
- A measurement or check that supports a claim in `docs/` gets a row in the validation log
  (next number, date, method, result). If it guards a number that could regress, make it a
  `data`-marked test under `tests/validation/`.

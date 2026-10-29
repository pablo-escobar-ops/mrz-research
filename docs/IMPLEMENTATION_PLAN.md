# Implementation plan

**Goal:** a mobile-deployable MRZ pipeline built on the paper's winning recipe:
SVTRv2-CTC OCR (OpenOCR pretrained → Syn-MRZ → MIDV-2020) and a segmentation detector chosen
from two mobile-relevant candidates (DINOv2-S vs. a MobileNetV3 U-Net). Training runs in
notebooks on a remote Colab runtime. All logic lives in `src/mrz/`.

**Benchmark protocol (fixed):** train on MIDV-2020 (validation carved out by `doc_id`), test on
MIDV-500 and MIDV-LAIT. Reference: the paper's Exp 2 rows in `PAPER_REFERENCE.md`.

Tick the boxes as work lands. A phase is done when its exit criteria are met.

---

## Phase 0: Scaffolding, tooling, notebook bootstrap

- [x] `pyproject.toml` (src layout, `requires-python >=3.10`, extras `train`, `export`, `dev`),
      ruff/mypy/pytest config, `.gitignore`, `.pre-commit-config.yaml`.
- [x] `mrz.utils`: `logging`, `seed`, `config` (YAML + `extends` + dotted overrides → pydantic),
      `device`, `run` (run dir with config/env/git info), `checkpoint` (atomic save, resume).
- [x] `mrz.colab`: detect the runtime, mount Drive, resolve data/run roots, copy data to local
      disk, report environment.
- [x] `notebooks/_bootstrap.md` (canonical first cell) + `notebooks/00_environment_check.ipynb`.
- [x] Push the repo to a private Git remote that the Colab runtime can clone from
      (`pablo-escobar-ops/mrz-research`, private; header-auth clone verified).
- [x] Run `00_environment_check.ipynb` on Colab via VS Code (2026-10-20, CPU runtime: Python
      3.13.16, torch 2.11.0, timm 1.0.30, smp 0.5.0, numpy 2.1.3, OpenCV 5.0.0). The GPU matmul
      check is still pending, and happens implicitly in notebook 03 on a T4.
- [x] tqdm progress bars on every long-running function (`mrz.utils.progress`).

**Exit:** local `ruff`, `mypy` and `pytest` are green. The environment-check notebook runs
end-to-end on a remote Colab runtime.

## Phase 1: `mrz.core`, ICAO 9303 domain layer

- [x] Alphabet, formats (TD1 3×30, TD2 2×36, TD3 2×44), check digits (7-3-1), field layouts,
      `parse_mrz` with per-check validity, `infer_format`.
- [x] Tests: ICAO specimen MRZs, mutation tests, edge cases.

**Exit:** tests green, and `mypy --strict` passes on `core`.

## Phase 2: Evaluation metrics (`mrz.eval`)

- [x] Text: Levenshtein, CER, PCR, line accuracy, full-MRZ accuracy, per-document aggregation,
      confusion pairs.
- [x] Segmentation: IoU / mIoU at 0.5. Oriented-box IoU and object P/R/F1 averaged over IoU
      0.50–0.80.
- [x] Paired Wilcoxon + Benjamini–Hochberg (used to compare the two detector candidates).

**Exit:** all metrics are unit-tested against hand-computed values.

## Phase 3: Data (MIDV-2020 train/val; MIDV-500 and MIDV-LAIT test)

- [x] Download helpers (resumable FTP, MD5-verified, MIDV-2020 tars streamed and filtered).
      Recorded in DATA_CARD.
- [x] **Investigate the annotation formats**: template-space MRZ lines + per-image document
      quad → homography (see DATA_CARD).
- [x] Dataset modules → unified, pydantic-validated JSONL manifest (`mrz.data.schema`).
- [x] Filters as views (`detection_usable`, `e2e_usable`). The per-line `cut_off` flag serves
      OCR.
- [x] Document-level train/val split of MIDV-2020 + leakage check.
- [x] `notebooks/01_prepare_data.ipynb`: download/restore → manifests → Drive, plus visual QA.
- [x] Run 01 on Colab, fill in the DATA_CARD counts table, and check the QA overlays. MIDV-2020
      has 28,949 non-template images (= paper), MIDV-500 has 4,500 (= paper). Overlays are correct
      for all capture types.
- [x] MIDV-LAIT fixes found through OCR error analysis: the rotated `irq_passport_05` template
      is handled. Line-quad drift on ~7 LAIT documents is documented in DATA_CARD (not fixable).
- [x] MIDV-2020 near-duplicate frame sub-sampling: available as `clip_frame_stride` on crop
      sources (default 1 = all frames; DEVIATIONS #15).
- [x] OCR line-crop caches (`mrz.ocr.crops`, notebook 02).
- [x] Detector image caches (`mrz.detect.cache`, notebook 04): images downscaled to a 640 px
      longer side + MRZ quad; masks are rasterised after augmentation instead of stored.

**Exit:** manifests built, counts compared against Table I, and the QA notebook shows correct
overlays.

## Phase 4: Syn-MRZ generator (`mrz.synth`)

- [x] Content (`mrz.synth.content`): random ICAO-valid TD1/TD2/TD3/MRV records (214 issuer
      codes, plausible dates, correct check digits, realistic filler runs). Seeded.
- [x] Rendering (`mrz.synth.render`) in OCR-B (CTAN `ocr-b-outline`, fetched by
      `mrz.synth.fonts.ensure_ocrb`, not vendored) with per-glyph jitter, spacing variation,
      baseline wave, bleed/thinning, gradients/texture/colour casts, rotation/shear, blur, motion
      blur, sensor noise, down/up-scaling, JPEG, and imprecise vertical crops.
- [x] **Licence decision (user, 2026-10-20):** acceptable. The font is used to render training
      images only and is never shipped with the app.
- [x] Torch `IterableDataset` wrapper with per-worker seeding (`mrz.ocr.data.SynthDataset`).

**Exit:** the gallery looks MRZ-like and every label validates (verified: 2,000/2,000 valid).
Throughput is 204 lines/s per CPU worker (after a 5× optimisation). The original "≥ 2k/s"
target was unrealistic for this level of degradation realism. If Colab's 2 CPUs starve the GPU,
pre-render a shard cache on a CPU-only runtime (Phase 5).

## Phase 5: OCR, SVTRv2-CTC (`mrz.ocr`)

- [x] Investigate which SVTRv2 variants OpenOCR ships pretrained weights for: **T (5.13M),
      S (11.25M), B (19.76M)**, English weights trained on Union14M-L-Filter (avg 94.8 / 96.1 /
      96.6% on the common benchmarks). The checkpoints are Google Drive folders, linked from
      `Topdu/OpenOCR/configs/rec/svtrv2/readme.md`; fetch them with `gdown` on Colab. The
      first-stage config is `svtrv2_rctc.yml`. **Start with SVTRv2-T** (mobile); fall back to
      S only if T misses the accuracy target.
- [x] Vendor the minimal model code with attribution (`mrz.ocr.svtrv2`, Apache-2.0,
      `third_party/OpenOCR-LICENSE`). Verified against the real SVTRv2-T checkpoint: every tensor
      loads. Zero-shot (no MRZ training, 48 px input) it reads 45.4% of MIDV-LAIT GT lines
      exactly, with 12.1% CER.
- [x] CTC codec (pure NumPy greedy decode) and preprocessing (resize to height 48, aspect-preserving
      right pad to 1024), shared by training, eval and the mobile reference.
- [x] Training loop (`mrz.ocr.train`): AdamW, AMP, grad accumulation, OneCycle, resumable
      (tested with a simulated disconnect), best checkpoint by val line accuracy, TensorBoard.
- [x] Configs `configs/ocr/svtrv2_t_stage{1_synth,2_midv2020}.yaml` and notebooks 02 (crops,
      CPU) and 03 (training + test, T4).
- [x] Run notebook 02 (CPU).
- [x] Run 03 (T4): stage 1 Syn-MRZ, stage 2 MIDV-2020. First stage-1 attempt (15k steps, lr
      3e-4): best real-val line accuracy 67.6% at step 1000, 64.1% at 2000. Stage 1 is now
      ≤ 4k steps at lr 1e-4 with early stopping (DEVIATIONS #14). Run of 2026-10-25: stage 1
      best val line accuracy 73.7%; stage 2 best 90.0% (CER 1.13%) at step 9,000 of 10,000.
- [x] Evaluate on GT crops of MIDV-500 / MIDV-LAIT (`evaluate_checkpoint`). First result
      (old protocol, fine-tuned): MIDV-500 82.5% line / 1.37% CER / 75.0% full (paper 76.8 /
      1.57 / 66.1); LAIT 85.5 / 0.90 / 77.2 (paper row is the MIDV-500-ft model, Exp 1).
- [ ] Re-run the test cell with the corrected protocol (DEVIATIONS #23): full-MRZ over
      complete images only, document-bootstrap intervals, zero-shot row, Table VI full-page
      subset. Write the gap analysis from those numbers.

**Exit:** Stage 2 reaches roughly the paper's reference (MIDV-500 line accuracy ≈ 76.8%, CER
≈ 1.6%; MIDV-LAIT ≈ 76.1% / 1.5%), or a written gap analysis.

## Phase 6: Detection candidates (`mrz.detect`)

- [x] Shared interface (raw RGB [0, 255] letterboxed input → logits at input resolution;
      normalisation inside the model), BCE+Dice loss (foreground-weighted), AdamW 3e-4, OneCycle
      cosine, 30 epochs, best-val-mIoU checkpoint, resumable (tested with a simulated
      disconnect). The paper's augmentation policy, applied as one homography so image and mask
      stay aligned (`mrz.detect.{preprocess,augment,data,losses,train}`).
- [x] **Candidate A: DINOv2-S**. Frozen ViT-S/14 (timm `vit_small_patch14_dinov2.lvd142m`) at
      518 RGB plus a multi-layer conv head: 23.41M params, 1.35M trainable (paper: 23.4M /
      1.36M). Pretrained weights load (verified locally).
- [x] **Candidate B: MobileNetV3-Large U-Net** (`segmentation_models_pytorch`, `tu-` timm encoder,
      ImageNet) at 384 gray: 4.54M params. Same protocol.
- [x] Evaluation code: mIoU and object F1 at cache resolution, per-image IoUs saved for the
      paired test (`mrz.detect.evaluate`), gap table vs. the paper (`mrz.eval.reference`),
      worst-case overlays (`mrz.detect.qa`). Notebooks 04 (cache, CPU) and 05 (training, T4).
- [x] Run notebook 04 (CPU), then 05 (T4): both candidates trained 2026-10-25 (30 epochs each,
      ~3.3 h DINOv2-S / ~2.4 h U-Net). Best MIDV-2020-val mIoU 93.86 / 94.14. The detector cache
      is now built on the VM per session instead of being stored on Drive.
- [x] Evaluate mIoU and object F1 on MIDV-500 / MIDV-LAIT: DINOv2-S 85.31 / 97.27 and
      84.84 / 96.24 (paper 86.94 / 97.90, 83.26 / 95.01); U-Net 86.44 / 96.86 and 85.93 / 97.31
      (paper U-Net-R50 87.08 / 98.23, 83.07 / 93.66). All within ~±3 points.

**Exit:** both candidates trained. DINOv2-S is near the paper's Exp-2 reference (mIoU ≈ 86.9 on
MIDV-500, ≈ 83.3 on MIDV-LAIT). **Met.**

## Phase 7: Geometry and line splitting (`mrz.geometry`, no torch)

- [x] Mask → source resolution (capped at 1024 px, DEVIATIONS #24). Largest CC → `approxPolyDP`
      quad with sub-pixel corner refinement → perspective warp. Fallback: `minAreaRect`
      (`mrz.geometry.block`).
- [x] Line split: aspect ≥ 7.5 → 2 lines, else 3. Otsu + CC sanity check, then vertical
      refinement; line quads mapped back to the source image (`mrz.geometry.lines`, #25).
- [x] 180° orientation handling (NOT IN PAPER): optional `try_rotate_180` retry (#27); whether to
      enable it by default is decided from notebook 06's ablation.
- [ ] Re-measure `height_scale` (1.15, #25) with oracle masks on **MIDV-2020 val** instead of
      MIDV-LAIT (a test set), and keep it only if the median ink/GT height still lands near 1.

**Exit:** with GT masks as an oracle detector, the line count is correct on ≥ 99% of
e2e-usable docs. **Met on MIDV-LAIT: 657/657** (quad path; rotated-box path 635/657). MIDV-500
is not available locally; notebook 06 covers it with the real detectors.

## Phase 8: End-to-end pipeline and detector selection

- [x] `MrzPipeline` with the paper's candidate rule (`mrz.pipeline.pipeline`): batched detection,
      geometry on threads, one batched OCR call per candidate round, per-stage timings.
- [x] Backends: PyTorch and ONNX Runtime behind one protocol (`mrz.pipeline.backends`).
- [x] E2E evaluation (`mrz.pipeline.evaluate`): Table IV per-document means, corpus metrics,
      detection quality, document bootstrap, paired Wilcoxon + BH. Notebook
      `06_benchmark_pipeline.ipynb` (verified end to end locally on MIDV-LAIT with stand-in models).
- [x] Run notebook 06 on Colab (T4), 2026-10-26 (run `20261026-083838_bench_pipeline`).
- [x] **Selection report** (`docs/DETECTOR_SELECTION.md`): **MobileNetV3-Large U-Net** chosen.
      Accuracy statistically tied (all BH-adjusted p ≥ 0.18), 18 vs 94 MB, 79 vs 1,187 ms per
      detector call on one CPU core.
- [x] Line-count retry (DEVIATIONS #29): the benchmark's worst readings were TD3 blocks split
      into 3 lines by the aspect rule; unparseable readings are now retried with 2 <-> 3 lines.
- [ ] Re-run notebook 06 sections 1 and 3 to measure the line-count retry (expected: most of the
      ~2% garbage readings recovered, mean CER towards the paper's).
- [ ] Check why the quad path is weak with real masks: quad-only loses ~10 points full-MRZ on
      MIDV-500 (vs ~4 with oracle masks). Add a rotated-box-only ablation; if it matches the
      paper rule, make it the first candidate (fewer OCR lines per image).

**Exit:** a detector is chosen with evidence. The E2E numbers are in the range of the paper's
Exp-2 DINOv2-S row (MIDV-500 ≈ 67.6% full-MRZ, MIDV-LAIT ≈ 82.6%). **Met:** DINOv2-S 71.3 / 81.0,
U-Net 69.5 / 81.3 full-MRZ (per-image means).

## Phase 9: Mobile export

- [x] ONNX export (opset 17, static spatial shapes, dynamic batch; no `onnxsim`, DEVIATIONS #28),
      parity on probabilities, masks and decoded strings (`mrz.export`, tested on all three
      architectures).
- [x] INT8 (dynamic, MatMul/Gemm) export; accuracy drop measured by notebook 06 section 6.
      FP16 is left to the mobile GPU/NPU delegates.
- [ ] Latency on desktop ORT (notebook 06 section 7) → then on-device (Android/iOS harness).
      Memory not measured yet.
- [ ] `docs/MOBILE_PORTING.md` + golden fixtures for the rule-based stages and the CTC decode.

## Phase 10: Deferred

- Private-data fine-tuning (on-prem GPU box only) and evaluation on the target domain.
- [x] On-prem bundle (`mrz.private`, `mrz.bundle`, notebook 08, `docs/PRIVATE_RUNBOOK.md`,
      DEVIATIONS #31): data contract + intake (document split, fine-tuning subset), line
      localization, recognizer (+ optional detector) fine-tune, baseline-vs-fine-tuned benchmark
      (crops + end to end, greedy + regex), ONNX export, aggregate-only reports with a leak scan,
      integrity-checked zip. Verified end to end from an unpacked bundle (TESTING V17).
- [x] On-prem notebook `09_onprem_finetune.ipynb`: the same workflow one step per section,
      with figures after each (`mrz.private.plots`: data and splits, localization, training
      curves, OCR and end-to-end benchmark with CIs and a significance verdict, failure modes,
      accuracy by format / capture / MRZ field); aggregate figures saved to `report/figures/`
      (TESTING V18).
- [x] Dataset collection in notebook 09 section 2 (`mrz.private.collect`, `collect` step):
      label JSON from StorageGRID (`analytics/extractions/staging/d=YYYY-MM-DD/`), parsed to
      the CSV (one-string MRZ cut into lines, document id from the MRZ), images from MinIO,
      and a per-document split from a seeded hash, stable as days are added (TESTING V19).
- [x] Review tool (`mrz.private.annotator`, `annotate` step): local, offline browser app to
      place MRZ corners and verify/correct the MRZ text per image against the pipeline's own
      line crops and the baseline's reading; reviews in `private_data/annotations.jsonl`,
      applied by `intake` (DEVIATIONS #32, TESTING V20).
- [ ] Build the bundle with notebook 08, transfer it, run it on the company machine; record the
      returned `report/` in `docs/RESULTS.md`.
- Improvements: checksum-aware post-processing, curved-document rectification, TD2 coverage.
- [x] Regex biasing of the OCR (Shi et al., Microsoft, arXiv:2111.06738): regex → DFA compiler,
      WFST Viterbi CTC decoder, ICAO line grammars, pipeline hook, notebook 07 (DEVIATIONS #30).
      Local check with the zero-shot recognizer: +10.8 pt line accuracy (TESTING V15).
- [ ] Run notebook 07 on Colab with the deployed recognizer; decide whether the biased decoder
      replaces greedy CTC (accuracy vs. decoding cost; port to Kotlin/Swift if adopted).
- [ ] Follow-up: encode the 7-3-1 check digits in the grammar (a check-digit automaton with
      state = running sum mod 10), so only check-digit-valid readings survive.

---

## Cross-cutting: information handling

- **Run dir** (`runs/<date>_<name>_<sha>/`): `config.resolved.yaml`, `env.json`, `git.json`,
  `sessions.jsonl` (commit + all packages per start/resume), `requirements.freeze.txt`,
  `diffs/` (if dirty), `inputs.json` (sha256 of every input file), `train.log`, `tb/`,
  `checkpoints/{last,best}.pt`, `metrics.json`, per-sample predictions (public data only).
  Details: `docs/REPRODUCIBILITY.md`; registry of all runs: `docs/RESULTS.md`.
- **Quality gates:** CI (pre-commit, mypy, pytest on 3.10 and 3.13) on every PR and push to
  `main`; validations outside the unit tests are logged in `docs/TESTING.md`.
- **Checkpoint:** model, optimizer, scheduler, scaler, epoch, step, best metric, RNG states and
  config. Written via temp file + rename (atomic), so a disconnect never corrupts it.
- **Persistence:** run dirs and processed data live on Drive. Data is copied to `/content/data`
  at session start for fast I/O.
- **Determinism:** seed everything. CTC backward on CUDA is non-deterministic (documented).
- **Privacy:** a `sensitivity` field (`public | private`) on every manifest. For private data
  evaluators write aggregates only, nothing is image-logged, and MRZ strings are hashed in logs.

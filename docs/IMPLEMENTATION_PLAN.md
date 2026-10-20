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
- [ ] Run `00_environment_check.ipynb` on a Colab T4 via VS Code (needs the user's token + Drive).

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

- [ ] Download helpers (idempotent, checksum, run on Colab → Drive). Record them in DATA_CARD.
- [ ] **Investigate the annotation formats first**: how to get the MRZ block quad and per-line
      text/quad in image coordinates for each dataset. Document this in DATA_CARD.
- [ ] Adapters → a unified manifest (Parquet): `image_id, dataset, image_path, sha256, doc_id,
      doc_type, mrz_format, mrz_quad, lines[{text, quad, cut_off}], image_wh, flags, split,
      sensitivity`.
- [ ] Filters as views: `has_mrz`, `ocr_usable`, `e2e_usable`. MIDV-2020 near-duplicate frame
      sub-sampling (NOT IN PAPER → DEVIATIONS).
- [ ] Document-level train/val split of MIDV-2020, plus a leakage test.
- [ ] Processed shards: detector images + masks at 384 (gray) and 518 (RGB), and rectified GT
      line crops for OCR. Store them on Drive and copy them to the VM at session start.

**Exit:** manifests built, counts compared against Table I, and a QA notebook shows overlays
correctly.

## Phase 4: Syn-MRZ generator (`mrz.synth`)

- [ ] Content: random ICAO-valid TD1/TD2/TD3 records (real country codes, plausible dates,
      correct check digits, realistic filler runs). Seeded.
- [ ] Rendering in OCR-B (freely licensed font, licence recorded) with character jitter, spacing
      variation, bleed, blur, rescale, JPEG, background texture, slight rotation, and imprecise
      vertical crops.
- [ ] On-the-fly `IterableDataset`, so no huge files need to be uploaded to Drive.

**Exit:** the gallery looks MRZ-like at 48×1024, every label validates, and throughput is
≥ 2k lines/s per worker.

## Phase 5: OCR, SVTRv2-CTC (`mrz.ocr`)

- [ ] Investigate which SVTRv2 variants OpenOCR ships pretrained weights for. Prefer the smallest
      variant with pretrained weights (mobile). Vendor the minimal model code with attribution
      (Apache-2.0).
- [ ] CTC codec (pure NumPy greedy decode) and preprocessing (resize to height 48, aspect-preserving
      right pad to 1024), shared by training, eval and the mobile reference.
- [ ] Training loop: AdamW, AMP, grad accumulation, resumable, best-checkpoint by val line accuracy.
- [ ] Stage 1: Syn-MRZ pretraining. Stage 2: fine-tune on MIDV-2020 train crops.
- [ ] Evaluate on GT crops of MIDV-500 / MIDV-LAIT.

**Exit:** Stage 2 reaches roughly the paper's reference (MIDV-500 line accuracy ≈ 76.8%, CER
≈ 1.6%; MIDV-LAIT ≈ 76.1% / 1.5%), or a written gap analysis.

## Phase 6: Detection candidates (`mrz.detect`)

- [ ] Shared interface, BCE+Dice loss (foreground-weighted), AdamW 3e-4, OneCycle cosine, 30
      epochs, best-val-IoU checkpoint. The paper's augmentation policy (rotation, motion blur,
      brightness/contrast, JPEG, perspective, zoom-out, stripe occlusion).
- [ ] **Candidate A: DINOv2-S**. Frozen ViT-S/14 at 518 RGB plus a light head (~1.4M trainable).
- [ ] **Candidate B: MobileNetV3-Large U-Net** (`segmentation_models_pytorch`) at 384 gray.
      Same protocol.
- [ ] Evaluate mIoU and object F1 on MIDV-500 / MIDV-LAIT.

**Exit:** both candidates trained. DINOv2-S is near the paper's Exp-2 reference (mIoU ≈ 86.9 on
MIDV-500, ≈ 83.3 on MIDV-LAIT).

## Phase 7: Geometry and line splitting (`mrz.geometry`, no torch)

- [ ] Mask → original resolution. Largest CC → `approxPolyDP` quad → perspective warp. Fallback
      to a `minAreaRect` warp.
- [ ] Line split: aspect ≥ 7.5 → 2 lines, else 3. Binarization + CC sanity check, then vertical
      refinement.
- [ ] 180° orientation handling (NOT IN PAPER).

**Exit:** with GT masks as an oracle detector, the line count is correct on ≥ 99% of
e2e-usable docs.

## Phase 8: End-to-end pipeline and detector selection

- [ ] `MrzPipeline` with the paper's candidate rule: accept the quad result if all check digits
      are valid, otherwise also run the rotated-box path and keep the better result.
- [ ] Backends: PyTorch and ONNX Runtime behind one protocol.
- [ ] E2E evaluation of both detectors (full-MRZ, line accuracy, CER) and paired Wilcoxon + BH.
- [ ] **Selection report** (`docs/DETECTOR_SELECTION.md`): accuracy vs. ONNX size vs. CPU latency.
      Pick one.

**Exit:** a detector is chosen with evidence. The E2E numbers are in the range of the paper's
Exp-2 DINOv2-S row (MIDV-500 ≈ 67.6% full-MRZ, MIDV-LAIT ≈ 82.6%).

## Phase 9: Mobile export

- [ ] ONNX export (opset ≥ 17, static shapes), `onnxsim`, parity test (logits and decoded strings).
- [ ] INT8/FP16 quantization with the accuracy drop reported.
- [ ] Latency/memory on desktop ORT, then on-device (Android/iOS harness, location decided later).
- [ ] `docs/MOBILE_PORTING.md` + golden fixtures for the rule-based stages and the CTC decode.

## Phase 10: Deferred

- Private-data fine-tuning (on-prem GPU box only) and evaluation on the target domain.
- Improvements: checksum-aware post-processing, curved-document rectification, TD2 coverage.

---

## Cross-cutting: information handling

- **Run dir** (`runs/<date>_<name>_<sha>/`): `config.resolved.yaml`, `env.json`, `git.json`,
  `train.log`, `tb/`, `checkpoints/{last,best}.pt`, `metrics.json`, `per_sample.parquet` (public
  data only).
- **Checkpoint:** model, optimizer, scheduler, scaler, epoch, step, best metric, RNG states and
  config. Written via temp file + rename (atomic), so a disconnect never corrupts it.
- **Persistence:** run dirs and processed data live on Drive. Data is copied to `/content/data`
  at session start for fast I/O.
- **Determinism:** seed everything. CTC backward on CUDA is non-deterministic (documented).
- **Privacy:** a `sensitivity` field (`public | private`) on every manifest. For private data
  evaluators write aggregates only, nothing is image-logged, and MRZ strings are hashed in logs.

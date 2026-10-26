# Results registry

Every run and data artefact behind a number in `docs/`, with what is needed to reproduce or
audit it. Newest first within each section. Run directories live on Drive under
`MyDrive/mrz/runs/<run id>/`; how to read them is in `docs/REPRODUCIBILITY.md`.

**Provenance levels.** Runs started after `2026-10-26` (PR "industrial reproducibility") record
`sessions.jsonl` (commit, dirty flag, all packages per session), `requirements.freeze.txt` and
`inputs.json` (sha256 of every input file). Earlier runs only have `config.resolved.yaml`,
`env.json` (10 key packages) and `git.json`, and their git sha is `null` (the `_nogit` bug,
fixed in `1decd58`). For those, the commit below is **recovered** from the commit line that the
notebook's bootstrap cell printed, or marked **unknown**.

## Model runs

| Run id | Notebook / config | Commit | Status | Key results |
|---|---|---|---|---|
| `20261026-083838_bench_pipeline_nogit` | 06 / `configs/pipeline/benchmark.yaml` | `b1d4a36` (recovered) | complete | E2E, detector selection, parity, INT8, latency: [below](#end-to-end-benchmark-2026-10-26) |
| `20261026-075905_bench_pipeline_nogit` | 06 | `1a92101` (recovered) | **superseded**: kernel killed (out of RAM) in section 5 (validation V11); sections 1–4 identical in setup to the run above | do not use |
| `20261025-160817_det_mnv3_unet_nogit` | 05 / `configs/detect/mnv3_unet.yaml` | `dad2f58` (recovered) | complete, 30 epochs, one session | best MIDV-2020-val mIoU 94.14 (epoch 12); test below |
| `20261025-122133_det_dinov2_s_nogit` | 05 / `configs/detect/dinov2_s.yaml` | session 1 unknown; resumed at step 8,000 under `dad2f58` | complete, 30 epochs | best MIDV-2020-val mIoU 93.86 (epoch 21); test below |
| `20261021-124100_ocr_svtrv2_t_stage2_midv2020_nogit` | 03 / `configs/ocr/svtrv2_t_stage2_midv2020.yaml` | started 2026-10-21 (unknown); resumed at step 5,000 under `80fd4b9` | complete, 10,000 steps | best MIDV-2020-val line accuracy 90.00% at step 9,000 (CER 1.13%, full MRZ 89.18%). **Deployed recognizer** |
| `20261021-105436_ocr_svtrv2_t_stage1_synth_nogit` | 03 / `configs/ocr/svtrv2_t_stage1_synth.yaml` | unknown (2026-10-21) | complete, 4,000 steps | best MIDV-2020-val line accuracy 73.73%; initialises stage 2 |

Caveat for the two OCR runs: stage 2 started 1 h 47 min after stage 1 and initialised from
stage 1's `best.pt` *at that moment* (`init.checkpoint` resolves the latest run's best). Whether
stage 1 had already reached its final best then is not recorded; future runs record the exact
init checkpoint hash in `inputs.json`.

## Experiments

| Experiment | Notebook / config | Status | Results |
|---|---|---|---|
| Regex biasing of the OCR (Shi et al., Microsoft; DEVIATIONS #30) | 07 / `configs/ocr/regex_bias.yaml` | **pending** Colab run with the deployed recognizer | Local indication only (zero-shot recognizer, 658 MIDV-LAIT lines, TESTING V15): greedy 47.26% line accuracy / 6.59% CER → biased 58.05% / 5.85%. Paper (passport MRZ, its own recognizer): CER 8.5% → 5.4% |
| Proprietary data: baseline vs fine-tuned (Exp 3; DEVIATIONS #31) | bundle from 08, `python -m mrz.private all` on-prem / `configs/private/onprem.yaml` | **pending**: bundle to be built and run on the company machine | Record here only the returned, leak-scanned `report/` (aggregates): bundle commit, `finetune_subset`, `benchmark.md` tables. Paper (its private set, Exp 3): OCR 96.43% full MRZ / 0.09% CER; end to end U-Net 96.42% / 0.42% CER |

## Data artefacts

| Artefact | Built by | Commit | Contents |
|---|---|---|---|
| Manifests `MyDrive/mrz/data/manifests/*.jsonl` | notebook 01 (2026-10-20); rebuilt by notebook 04 on 2026-10-25 | `dad2f58` for the rebuild (recovered; EXIF-aware image sizes) | MIDV-2020 29,349 images (train 24,955 / val 4,394, split by document); MIDV-500 4,500 (e2e-usable 3,828); MIDV-LAIT 700 (e2e-usable 657). Counts vs the paper: `docs/DATA_CARD.md` |
| Raw archives `MyDrive/mrz/data/raw_archives/*.tar` | notebook 01 (2026-10-20) | unknown | MD5-verified downloads (DATA_CARD) |
| OCR crop caches `MyDrive/mrz/data/crops/*.tar` | notebook 02 (before 2026-10-21) | unknown | Built from manifests made **before** the EXIF fix: for the 400 MIDV-2020 phone photos, line `cut_off` flags were computed against swapped image sizes, so some photo lines may be wrongly included or excluded. Crop pixels are correct (decoding always applied EXIF). Affects training data only (photos are 1.4% of MIDV-2020 images). Test sets: MIDV-500 frames were re-encoded without EXIF; MIDV-LAIT frames passed the decoded-size check (V13) |
| Detector caches | notebook 04 (2026-10-25, then stored on Drive); now rebuilt per session by `ensure_cache` | `dad2f58` | 640 px images + MRZ quads. The Drive copies are obsolete (PR #3) |

Since this PR, manifests and caches carry an `<file>.provenance.json` sidecar (sha256, commit,
time, settings) and training/benchmark runs fingerprint them in `inputs.json`.

## Detector test (notebook 05, 2026-10-25)

Exp 2 (train MIDV-2020; test MIDV-500 4,500 images, MIDV-LAIT 680 detection-usable images).
mIoU at threshold 0.5 / object F1 (oriented-box IoU averaged over 0.50–0.80), in %.

| Test set | DINOv2-S | Paper DINOv2-S | MobileNetV3 U-Net | Paper U-Net-R50 |
|---|---|---|---|---|
| MIDV-500 | 85.31 / 97.27 | 86.94 / 97.90 | 86.44 / 96.86 | 87.08 / 98.23 |
| MIDV-LAIT | 84.84 / 96.24 | 83.26 / 95.01 | 85.93 / 97.31 | 83.07 / 93.66 |

Files: `<det run>/test_{midv500,midvlait}.json` and `_predictions.jsonl`.

## OCR on ground-truth crops

Pending with the corrected protocol (DEVIATIONS #23): notebook 03's test cell has not been run
since the protocol change. The only result so far used the old protocol (before `4e7261d`):
MIDV-500 line accuracy 82.5% / CER 1.37% / full MRZ 75.0% (paper 76.8 / 1.57 / 66.1);
MIDV-LAIT 85.5 / 0.90 / 77.2 (paper row is the MIDV-500-fine-tuned model). Treat as indicative.

## End-to-end benchmark (2026-10-26)

Run `20261026-083838_bench_pipeline_nogit`, commit `b1d4a36`, PyTorch fp16 on a Colab T4,
recognizer = stage-2 run above. Per-image means as in the paper's Table IV, in %; brackets =
95% bootstrap over physical documents (MIDV-500: 15, MIDV-LAIT: 34). This run predates the
line-count retry (DEVIATIONS #29), i.e. it is the **paper rule**.

| Test set | Metric | DINOv2-S | MobileNetV3 U-Net | Paper DINOv2-S | Paper U-Net-R50 |
|---|---|---|---|---|---|
| MIDV-500 (3,828) | full MRZ | 71.29 [58.7, 81.2] | 69.51 [54.2, 81.6] | 67.60 | 71.14 |
| | line accuracy | 79.75 | 78.28 | 78.72 | 79.50 |
| | CER | 2.84 | 2.65 | 1.75 | 2.60 |
| | detection quality (CER < 50%) | 98.04 | 98.35 | 99.45 | 98.95 |
| MIDV-LAIT (657) | full MRZ | 80.97 [68.5, 91.1] | 81.28 [69.0, 91.8] | 82.62 | 86.77 |
| | line accuracy | 89.27 | 89.04 | 90.38 | 92.54 |
| | CER | 0.77 | 0.68 | 0.33 | 0.27 |

Paired Wilcoxon + BH (DINOv2-S vs U-Net, 6 tests): no significant difference, smallest
adjusted p = 0.18.

Candidate-rule ablation (full MRZ, MIDV-500 / MIDV-LAIT): DINOv2-S quad only 61.34 / 63.32,
paper rule 71.29 / 80.97, + 180° retry 71.29 / 79.60; U-Net quad only 61.10 / 68.49, paper
69.51 / 81.28, + 180° 69.51 / 79.00. The 180° retry stays off.

Deployment (ONNX Runtime, Colab CPU core, Xeon 2.0 GHz, p50): detector 1,187 ms (DINOv2-S) vs
79 ms (U-Net); recognizer 1,391 ms per 2-line document; pipeline 3,982 ms vs 2,198 ms (fp32),
3,552 vs 1,980 ms (INT8). ONNX sizes: OCR 20.7 MB (INT8 7.7), DINOv2-S 93.8 (30.2), U-Net
18.2 (no INT8 effect). Parity fp32: max \|Δp\| ≤ 7.5e-5, mask IoU 1.0, 34/34 lines identical.
INT8 on a 449-image subset: DINOv2-S −1.0 / −1.5 pt full MRZ, U-Net (INT8 OCR only) +0.3 /
+1.5 pt. Decision: `docs/DETECTOR_SELECTION.md` (MobileNetV3 U-Net).

## Recording a new result

1. Runs record themselves (`start_run`, `record_inputs`); notebooks print the bootstrap commit.
2. Add a row to **Model runs** with run id, notebook/config, commit (`git.json` /
   `sessions.jsonl`), status and the headline numbers, and a section for any table reported
   elsewhere in `docs/`.
3. Superseded or failed runs stay listed, marked as such, so no number loses its source.

# Model card: on-device MRZ reader

Version: benchmark run `20261026-083838_bench_pipeline` (commit `b1d4a36`) plus the line-count
retry (`1decd58`, not yet measured). Owner: this repository. Last updated 2026-10-26.

## System

`image -> MRZ detector (mask) -> block quad -> line split -> SVTRv2-CTC per line -> ICAO check digits`

| Component | Model | Source run | ONNX | Notes |
|---|---|---|---|---|
| Detector | MobileNetV3-Large U-Net, 4.54 M params, 384 × 384 gray (RGB uint8 in) | `20261025-160817_det_mnv3_unet` (`best.pt`, epoch 12) | `det_mnv3_unet.onnx`, 18.2 MB fp32 | chosen over DINOv2-S: `docs/DETECTOR_SELECTION.md` |
| Recognizer | SVTRv2-T + CTC, 5.11 M params, 48 × 1024, 37 symbols + blank | `20261021-124100_ocr_svtrv2_t_stage2_midv2020` (`best.pt`, step 9,000) | `ocr_svtrv2_t.onnx`, 20.7 MB fp32 (INT8 7.7 MB, not yet validated on full sets) | OpenOCR weights → Syn-MRZ → MIDV-2020 |
| Rules | block extraction, line splitting, candidate rule, check digits | `src/mrz/geometry`, `src/mrz/pipeline` | – | reference for the Kotlin/Swift port |

The ONNX files are exported per benchmark run into `<bench run>/onnx/`; fp32 parity with
PyTorch is exact (max \|Δp\| ≤ 7.5e-5, identical decodes).

## Intended use

Reading the machine-readable zone of passports (TD3) and other ICAO 9303 documents from a
single phone-camera photo, on the device. The output is the MRZ lines plus whether all check
digits are valid; downstream code should treat a reading with invalid check digits as
unconfirmed.

Out of scope / not validated:
- **TD1 ID cards and TD2 documents:** no TD1 test data at all, and TD2 only as one MIDV-500 document
  (`deu_id_old`). The private-data phase is meant to cover ID cards.
- Video-rate scanning: one image takes ~2.2 s on a desktop CPU core (OCR ~95% of it); on-device
  numbers are pending (Phase 9).
- Documents other than the MIDV families' specimen passports; real issued documents (private
  phase).

## Training data

Public data only: MIDV-2020 (400 documents of 4 passport types; train 340 / validation 60
documents, split by document) and synthetic Syn-MRZ lines (TD1/TD2/TD3 layouts, rendered in
OCR-B). Details, licences and counts: `docs/DATA_CARD.md`.

## Evaluation (Exp 2: train MIDV-2020, test MIDV-500 and MIDV-LAIT)

Full numbers and sources: `docs/RESULTS.md`. Deployed configuration, paper rule (before the
line-count retry), PyTorch on GPU:

| Test set | Full MRZ | Line accuracy | CER | Detection quality (CER < 50%) |
|---|---|---|---|---|
| MIDV-500 (3,828 images, 15 documents) | 69.51 [54.2, 81.6] | 78.28 | 2.65 | 98.35 |
| MIDV-LAIT (657 images, 34 documents) | 81.28 [69.0, 91.8] | 89.04 | 0.68 | 99.85 |

Per-image means, as in the paper's Table IV (paper U-Net-R50: 71.14 / 79.50 / 2.60 and
86.77 / 92.54 / 0.27). Brackets: 95% bootstrap over physical documents; with 15–34 documents
per test set, differences of a few points are not significant.

## Known limitations and failure modes

- **Line count:** the paper's aspect rule split TD3 blocks into 3 lines under steep perspective
  or when the mask covered text above the MRZ; ~2% of MIDV-500 images were read as garbage.
  Mitigated by the line-count retry (DEVIATIONS #29), effect not yet measured.
- **Motion blur and steep angles** (e.g. MIDV-500 `34_mda_passport` hand-held frames) are
  unreadable for this OCR.
- **The 4-corner quad path is weak with real masks:** reading only the quad loses ~10 points full
  MRZ on MIDV-500; the rotated-box fallback recovers it at extra OCR cost.
- **Check-digit-based selection** cannot work on specimens with invalid check digits (all of
  MIDV-LAIT); there the reading is chosen by OCR confidence.
- The upside-down retry (`try_rotate_180`) hurt MIDV-LAIT and stays off; documents rotated by
  180° are not handled.

## Privacy

MRZ text is personal data. Inference is designed to run on the device; no image or MRZ string
needs to leave it. Private data is never used off-premises, and evaluation on it reports
aggregates only (CLAUDE.md).

## Provenance

Every component above can be traced through `docs/RESULTS.md` (run ids, commits, configs) and
re-created by `docs/REPRODUCIBILITY.md`. Deviations from the paper: `docs/DEVIATIONS.md`.

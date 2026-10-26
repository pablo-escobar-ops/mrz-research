# Detector selection: MobileNetV3-Large U-Net

**Decision (2026-10-26): the MobileNetV3-Large U-Net (`mnv3_unet`, `configs/detect/mnv3_unet.yaml`)
is the deployed detector.** DINOv2-S is not taken further.

The two candidates read MRZs equally well (no significant difference on any metric, either test
set), and the U-Net is 5× smaller and ~15× faster on a CPU core. On a phone the detector runs
once per capture, so its speed and size are what separate them.

## Evidence

Sources: notebook 05 (detector training and test, runs `20261025-122133_det_dinov2_s` and
`20261025-160817_det_mnv3_unet`) and notebook 06 (end-to-end benchmark, run
`20261026-083838_bench_pipeline`; per-image predictions, `selection.json`, `parity.json` and
latency tables are in that run directory on Drive). The recognizer is the same for both:
SVTRv2-T stage 2 (`20261021-124100_ocr_svtrv2_t_stage2_midv2020`, best MIDV-2020-val line
accuracy 90.0%). Protocol: Exp 2 (train MIDV-2020, test MIDV-500 and MIDV-LAIT).

### Detection (notebook 05), vs. the paper's Exp-2 rows

| Test set | Metric | DINOv2-S | Paper DINOv2-S | MobileNetV3 U-Net | Paper U-Net-R50 |
|---|---|---|---|---|---|
| MIDV-500 | mIoU | 85.31 | 86.94 | **86.44** | 87.08 |
| MIDV-500 | object F1 | **97.27** | 97.90 | 96.86 | 98.23 |
| MIDV-LAIT | mIoU | 84.84 | 83.26 | **85.93** | 83.07 |
| MIDV-LAIT | object F1 | 96.24 | 95.01 | **97.31** | 93.66 |

Best MIDV-2020-val mIoU: 93.86 (DINOv2-S), 94.14 (U-Net). Both reproduce the paper within
~±3 points.

### End-to-end (notebook 06, PyTorch on a T4), per-image means as in the paper's Table IV

| Test set | Metric | DINOv2-S | MobileNetV3 U-Net | Paper DINOv2-S | Paper U-Net-R50 |
|---|---|---|---|---|---|
| MIDV-500 (3,828 images) | full MRZ | 71.29 [58.7, 81.2] | 69.51 [54.2, 81.6] | 67.60 | 71.14 |
| | line accuracy | 79.75 | 78.28 | 78.72 | 79.50 |
| | CER | 2.84 | 2.65 | 1.75 | 2.60 |
| MIDV-LAIT (657 images) | full MRZ | 80.97 [68.5, 91.1] | 81.28 [69.0, 91.8] | 82.62 | 86.77 |
| | line accuracy | 89.27 | 89.04 | 90.38 | 92.54 |
| | CER | 0.77 | 0.68 | 0.33 | 0.27 |

Brackets: 95% bootstrap intervals over physical documents (MIDV-500 has 15, LAIT 34). Both
pipelines are within the paper's range (Phase 8 exit criterion). The higher mean CER comes
from ~2% of images read as garbage (detection quality, CER < 50%: 98.0% / 98.4% on MIDV-500,
paper DINOv2-S 99.45%); see "Follow-up" below.

**Paired tests** (two-sided Wilcoxon on per-image CER, line accuracy and full-MRZ match,
Benjamini–Hochberg over all six tests): no difference is significant. Smallest adjusted
p = 0.18 (MIDV-500 full MRZ, DINOv2-S +1.8 points); on MIDV-LAIT the U-Net is marginally ahead
(p_adj = 0.88). The test treats frames of one document as independent, which overstates
significance, so the conclusion "no detectable difference" is conservative.

### Deployment cost (notebook 06, ONNX Runtime, Colab CPU core, Intel Xeon 2.0 GHz)

| | DINOv2-S | MobileNetV3 U-Net |
|---|---|---|
| Parameters | 23.41 M | 4.54 M |
| ONNX fp32 | 93.8 MB | 18.2 MB |
| ONNX dynamic INT8 | 30.2 MB | 18.2 MB (convolutions only: nothing is quantized) |
| Detector latency, 1 thread (p50) | 1,187 ms | **79 ms** |
| Pipeline latency, 1 thread, fp32 (p50) | 3,982 ms | **2,198 ms** |
| INT8 detector vs. fp32 (parity, mean mask IoU) | 0.78 | 1.00 (identical model) |
| INT8 pipeline, subset (383 + 66 images), full MRZ vs. fp16 GPU | −1.0 / −1.5 pt | +0.3 / +1.5 pt |
| T4 throughput, MIDV-500 (batch 8) | 17.7 img/s | 22.3 img/s |

PyTorch ↔ ONNX parity (fp32) is exact for all three models: max probability difference ≤ 7.5e-5,
mask IoU 1.0, all 34 test lines decoded identically.

## Why not DINOv2-S

- No accuracy advantage that survives the paired test, and the point estimates split by test set.
- 15× slower detector on a CPU core (1.2 s), which would add more than a second per capture.
- 94 MB fp32; INT8 brings it to 30 MB but perturbs the masks (IoU 0.78 against fp32) and costs
  1–1.5 points end to end.

## What this does not settle

- **The OCR dominates latency.** With the U-Net, SVTRv2-T takes ~2.1 s of the 2.2 s pipeline on
  one Colab core (~0.7 s per line, 3.0 lines per image on the latency sample, whose MIDV-LAIT
  half always runs the fallback). On-device measurement (Phase 9) decides whether it needs
  acceleration (INT8, NNAPI / Core ML) or a smaller input.
- **INT8 OCR** (20.7 → 7.7 MB, −12% latency) showed no loss on the 449-image subset, which can't
  resolve differences of 1–2 points: confirm on the full test sets before shipping it.
- Colab's 2 vCPUs are one physical core, so the 1- vs. 2-thread rows are not a scaling result.

## Follow-up from the benchmark

The worst end-to-end readings were TD3 blocks split into **3** lines: the paper's aspect rule
(≥ 7.5 → 2 lines) fails under steep perspective and when the mask also covers text above the
MRZ (e.g. the U-Net on `17_deu_passport_old`). The pipeline now retries an unparseable reading
with the other line count (DEVIATIONS #29). Re-run notebook 06 sections 1 and 3 to measure the
effect; the line-count retry does not change the detector choice, which rests on cost.

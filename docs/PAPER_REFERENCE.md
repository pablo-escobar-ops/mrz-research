# Paper reference: spec and target numbers

Source: Eberdorfer & Brandmayr, *An On-Premise Deep-Learning Pipeline for Robust MRZ Extraction
from Real-World Identity-Document Images*. The tables below were reconstructed from the PDF's text
layer, which scrambles columns, and cross-checked against numbers quoted in the paper's prose.
If a value looks off, re-check the PDF.

> This project does **not** re-run the paper's comparisons (see `DEVIATIONS.md` #1). The numbers
> below are sanity references. The rows that matter most to us are the Exp-2 rows (train
> MIDV-2020, test MIDV-500 / MIDV-LAIT) for DINOv2-S and the fine-tuned SVTRv2.

## 1. Pipeline

| Stage | Type | Paper details |
|---|---|---|
| (i) Detection | learned | Binary segmentation of the MRZ region. The mask is thresholded and mapped back to the original resolution. |
| (ii) Block extraction | rules | Largest connected component -> approximate quadrilateral. If 4 corners: perspective transform to an axis-aligned crop. If the result is **not** a complete MRZ with valid check digits, fall back to a **rotated bounding box**, re-run splitting and OCR, and keep the better of the two results. |
| (iii) Line splitting | rules | Aspect ratio w/h **≥ 7.5** → 2 lines (TD2/TD3), split equidistantly; otherwise 3 lines (TD1). Each line gets a binarization + connected-component sanity check, then **vertical refinement** that trims excess background. |
| (iv) OCR | learned | SVTRv2 + CTC. Dictionary `0-9 A-Z <` (37 symbols + CTC blank). Colour input resized to **48×1024** with aspect-preserving padding. Max length 44. **No post-processing** in the evaluation: no O/0 fixes, no filler insertion. |

## 2. Detection models and training

| Model | Params (paper) | Input | Notes |
|---|---|---|---|
| HED-MRZ | ~65k | 384×384 gray | Re-implemented from Ershova et al. 2024 (conv + Fast Hough Transform layers). This is a "literature-inspired baseline", not an exact reproduction. |
| U-Net (ResNet-50) | 71.8M | 384×384 gray | Classical segmentation reference. |
| DINOv2-S | 23.4M total / 1.36M trainable | 518×518 RGB | Frozen ViT-S/14 backbone + trained segmentation head. |
| DINOv3-L | 305.1M / 2.02M trainable | 512×512 RGB | **Skipped in this project.** |

Shared training protocol:
- AdamW, lr **3e-4**, OneCycle schedule with cosine annealing, **30 epochs**.
- Loss: **BCE + Dice** with increased foreground weight (the weight is not given → NOT IN PAPER).
- Fixed seed. Checkpoint selected on **best validation IoU**.
- Augmentations: random rotation, motion blur, brightness/contrast jitter, JPEG artefacts, random
  perspective, zoom-out, stripe occlusion. Magnitudes and probabilities are not given → NOT IN PAPER.
- Not given (NOT IN PAPER): batch size, weight decay, head architecture for DINOv2, mask
  threshold (0.5 assumed from the mIoU definition), the validation split of the public train sets.

## 3. OCR model and training

- SVTRv2 CTC recognizer ("PaddleOCR family"). We use the PyTorch implementation from OpenOCR.
- Multi-stage transfer learning. Every stage uses AdamW and initialises from the previous stage:
  0. general pretrained weights (PaddleOCR) → **we use OpenOCR's pretrained SVTRv2 weights; the
     CTC head is re-initialised for 38 classes**
  1. pretrain on **Syn-MRZ** (synthetic)
  2. fine-tune on the public MIDV train set of the experiment
  3. fine-tune on private data (**deferred**)
- Not given (NOT IN PAPER): model size variant (T/S/B), lr, epochs, batch size, augmentations
  during OCR training, synthetic corpus size.

### Syn-MRZ generator
Based on the Dynamsoft synthetic MRZ dataset approach. It renders isolated TD1/TD2/TD3 lines in
**OCR-B** with character jitter, spacing variation, blur, bleed, rescaling and JPEG compression.

## 4. Datasets and protocol

| Dataset | Images with MRZ | Unique docs | TD1 | TD3 |
|---|---|---|---|---|
| MIDV-500 | 4,500 | 14* | 0 | 4,200* |
| MIDV-2020 | 28,949 | 400* | 0 | 28,949* |
| MIDV-LAIT | 180* | — | 0 | 180* |
| Private | 1,873 | 680 | 1,293 | 580 |

\*These cells are garbled in the PDF text layer. Re-derive them from the datasets themselves when
we build the manifests.

Filtering: exclude images without an MRZ (e.g. ID-card fronts). For OCR, remove cut-off lines.
For E2E, remove documents with any cut-off line. Sub-sample near-duplicate video frames in
MIDV-2020 for OCR/E2E (the rule is NOT IN PAPER).

| Experiment | Train | Test |
|---|---|---|
| Exp 1 | MIDV-500 | MIDV-2020, MIDV-LAIT |
| Exp 2 | MIDV-2020 | MIDV-500, MIDV-LAIT |
| Exp 3 (deferred) | Private 70/15/15 document-level split | Private |

## 5. Metrics

- **Detection:** mIoU (threshold 0.5). Object P/R/F1 with **oriented-box IoU averaged over
  thresholds 0.50–0.80** (Ershova et al.). Share of samples with per-sample **CER < 50%** (Gayer
  et al. "detection quality").
- **OCR / E2E:** full-MRZ accuracy (whole document exact), line accuracy, CER, PCR, and
  character macro-F1 (Liu et al.).
  - `CER = Σ lev(p_i, g_i) / Σ |g_i|`
  - `PCR = 1 − Σ min(lev(p_i, g_i), |g_i|) / Σ |g_i|`
- **Statistics:** two-sided **paired Wilcoxon signed-rank** tests, with **Benjamini–Hochberg**
  correction within each family of tests.
- Robustness (private only in the paper): 5 seeds, and 5 document-level splits.

## 6. Target numbers (replication targets; DINOv3-L omitted)

### Detection: mIoU (%) / object F1
| Exp | Test | HED-MRZ | U-Net | DINOv2-S |
|---|---|---|---|---|
| 1 | MIDV-2020 | 55.59 / 68.97 | 86.20 / 94.76 | 84.94 / 91.13 |
| 1 | MIDV-LAIT | 64.95 / 74.83 | 85.17 / 92.78 | 84.95 / 92.15 |
| 2 | MIDV-500 | 69.37 / 86.19 | 87.08 / 98.23 | 86.94 / 97.90 |
| 2 | MIDV-LAIT | 69.54 / 89.21 | 83.07 / 93.66 | 83.26 / 95.01 |
| 3 | Private | 56.35 / 37.83 | 95.63 / 99.46 | 95.59 / 99.49 |

### OCR on ground-truth line crops: full-MRZ / line / CER / PCR (%)
| Test | Model | Full | Line | CER | PCR |
|---|---|---|---|---|---|
| MIDV-500 | PP-OCRv3 (best generic) | 52.84 | 61.66 | 9.55 | 90.45 |
| MIDV-500 | SVTRv2 Syn-MRZ | 53.64 | 65.84 | 4.93 | 95.07 |
| MIDV-500 | SVTRv2 + MIDV-2020 ft | 66.06 | 76.81 | 1.57 | 98.43 |
| MIDV-2020 | PP-OCRv5 (best generic) | 45.89 | 54.27 | 12.48 | 87.52 |
| MIDV-2020 | SVTRv2 Syn-MRZ | 59.77 | 65.69 | 6.54 | 93.46 |
| MIDV-2020 | SVTRv2 + MIDV-500 ft | 74.39 | 81.68 | 1.69 | 98.31 |
| MIDV-LAIT | PP-OCRv5 (best generic) | 49.68 | 62.01 | 5.67 | 94.33 |
| MIDV-LAIT | SVTRv2 Syn-MRZ | 52.70 | 65.23 | 5.11 | 94.89 |
| MIDV-LAIT | SVTRv2 + MIDV-500 ft | 66.03 | 76.13 | 1.52 | 98.48 |
| Private | SVTRv2 + private ft | 96.43 | 98.01 | 0.09 | 99.91 |

The paper has **no** MIDV-2020-fine-tuned row on MIDV-LAIT: its LAIT row is the Exp-1 model
(fine-tuned on MIDV-500). Our Exp-2 LAIT result therefore has no like-for-like target; only the
Syn-MRZ row is protocol-independent. Table III's PDF text layer shifts each block's values down
by one row; the values above were re-aligned (generic baseline, Syn-MRZ, fine-tuned).

### End-to-end: full-MRZ / line / CER (%), per-document means
| Exp | Test | HED-MRZ | U-Net | DINOv2-S |
|---|---|---|---|---|
| 1 | MIDV-2020 | 35.66 / 39.05 / 34.15 | 68.03 / 74.84 / 5.82 | 66.46 / 73.76 / 6.47 |
| 1 | MIDV-LAIT | 53.08 / 60.08 / 18.40 | 73.54 / 82.08 / 1.25 | 70.00 / 79.15 / 1.37 |
| 2 | MIDV-500 | 66.24 / 73.99 / 7.92 | 71.14 / 79.50 / 2.60 | 67.60 / 78.72 / 1.75 |
| 2 | MIDV-LAIT | 70.46 / 79.85 / 2.43 | 86.77 / 92.54 / 0.27 | 82.62 / 90.38 / 0.33 |
| 3 | Private | 46.24 / 54.78 / 24.84 | 96.42 / 98.09 / 0.42 | 96.42 / 98.33 / 0.07 |

### Comparison with prior work (MIDV-500)
- Detection quality (CER < 50%): HED 91.98, U-Net 98.95, DINOv2-S 99.45. E2E char macro-F1: HED
  93.25, U-Net 96.79, DINOv2-S 97.35.
- PCR on the filtered "all four corners visible" subset (5,142 lines): SVTRv2 Syn-MRZ **95.66**,
  SVTRv2 + MIDV-2020 ft **98.62**. Reproduced PP-OCR baselines: v3 91.73, v4 90.54, v5 88.50.

### Error analysis reference
Across the MIDV cross-dataset evaluations, 48.2% of imperfect lines are off by exactly 1
character. Top confusions: S↔5, M↔F, X↔V.

## 7. Paper's own limitations (relevant later, not for replication)
- No checksum-aware post-processing. This is the obvious first improvement.
- Inference latency and memory were not measured. We must measure them for mobile.
- No TD2 data anywhere, and TD1 appears only in private data.
- Heuristic rectification can truncate lines on strongly curved documents.

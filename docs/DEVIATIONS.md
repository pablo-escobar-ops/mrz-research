# Deviations from the paper

Intentional differences from the paper, and every detail the paper does not specify (marked
`NOT IN PAPER`), each with a rationale.

| # | Area | Paper | Ours | Reason |
|---|---|---|---|---|
| 1 | Scope | Comparative study (4 detectors, 4 OCR systems, 3 experiments) | Adopt the winners: SVTRv2 OCR only; detectors limited to two mobile-relevant candidates | The paper already settled the comparison; our question is mobile deployment |
| 2 | OCR framework | PaddleOCR SVTRv2 | PyTorch SVTRv2 (OpenOCR) | Single PyTorch stack, cleaner ONNX export |
| 3 | Detectors | HED-MRZ, U-Net-R50, DINOv2-S, DINOv3-L | DINOv2-S vs. MobileNetV3-Large U-Net | HED-MRZ is clearly inferior. U-Net-R50 and DINOv3-L are too large for mobile |
| 4 | Protocol | Exp 1, 2, 3 | Exp 2 only (train MIDV-2020 → test MIDV-500, MIDV-LAIT) | Largest public training set; Exp 3 (private) is deferred |
| 5 | Compute | 1× RTX 5090 | Free Colab T4 | Budget; we use AMP + grad accumulation |
| 6 | Detector target | "pixel-level mask of the MRZ region" (extent undefined) | Bounding quad of all MRZ lines, padded vertically by 0.35 × mean line height (`DEFAULT_BLOCK_PAD_RATIO`) | NOT IN PAPER; this padding keeps the line splitter's margins inside the mask |
| 7 | Validation split | Not described for the public experiments | 15% of MIDV-2020 *documents* (seeded hash order), used for checkpoint selection only | NOT IN PAPER |
| 8 | Image storage | — | MIDV-500 TIFF frames re-encoded as JPEG q95 | 10× smaller on the VM and Drive; q95 artefacts are far below the capture noise |
| 9 | OCR model size | Not given | SVTRv2-**T** (5.1M params, OpenOCR English weights) first; S only if T misses the target | Mobile budget; NOT IN PAPER |
| 10 | OCR head init | Re-initialised for 38 classes | Rows of the pretrained 95-class classifier copied for blank + the 37 MRZ symbols (all present in the English dictionary) | Same label space, warm start (zero-shot it already reads MRZ crops). NOT IN PAPER |
| 11 | OCR input encoding | 48 × 1024 | 48 × 1024, aspect kept up to 1024 then squeezed; `x/127.5 − 1`; right padding = 0 (mid-grey) | Normalisation and padding are NOT IN PAPER; they follow the OpenOCR weights |
| 12 | OCR crops | "ground-truth line crops" (window undefined) | Line quad + 0.3 line heights left/right, 0.15 above/below (`eval_window`). Training samples random windows (0–0.8 / −0.06–0.5) plus light photometric augmentation | NOT IN PAPER; the random windows mimic the line splitter's imprecision |
| 13 | OCR stage 2 data | MIDV-2020 only | MIDV-2020 train crops + 25% Syn-MRZ batches | MIDV-2020 is TD3-only. Synthetic TD1/TD2 batches prevent forgetting (TD1 matters for the private ID cards). NOT IN PAPER |
| 14 | OCR schedule | AdamW (rest not given) | AdamW, wd 0.05 (no decay on norms/biases), OneCycle cosine with 7.5% warm-up, batch 64, AMP, grad clip 5. Stage 1: lr 3e-4, 15k steps; stage 2: lr 1e-4, 10k steps; best checkpoint by MIDV-2020-val line accuracy | OpenOCR recipe scaled to one T4. NOT IN PAPER |
| 15 | MIDV-2020 near-duplicates | "sub-sampled" (rule not given) | All clip frames kept for now (`clip_frame_stride: 1`, configurable) | A crop cache makes the extra frames cheap; revisit if training overfits clip sequences |

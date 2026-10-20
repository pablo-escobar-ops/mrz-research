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

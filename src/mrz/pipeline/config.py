"""End-to-end pipeline settings (``configs/pipeline/*.yaml``).

Paper, Sec. II-D fixes the threshold (0.5), the aspect rule (7.5) and the candidate rule (quad
first, rotated box if the check digits fail). Everything else is NOT IN PAPER (DEVIATIONS #24-29).
"""

from mrz.geometry.block import DEFAULT_EPSILONS, DEFAULT_MAX_AREA_DEVIATION
from mrz.geometry.lines import SplitParams
from mrz.utils.config import StrictModel


class SplitConfig(StrictModel):
    """Line splitting (``mrz.geometry.lines.SplitParams``)."""

    aspect_threshold: float = 7.5
    analysis_line_height: int = 32
    search_pad: float = 0.25
    window: float = 0.75
    profile_threshold: float = 0.35
    min_text_height: float = 0.3
    max_text_height: float = 1.1
    min_chars: int = 8
    fallback_height: float = 0.65
    height_scale: float = 1.15

    def params(self) -> SplitParams:
        """The geometry-layer parameter object."""
        return SplitParams(**self.model_dump())


class PipelineConfig(StrictModel):
    """Inference settings shared by the PyTorch and ONNX Runtime backends."""

    threshold: float = 0.5  # paper: mask threshold
    # Post-processing resolution of the mask: the probability map is upsampled to the source
    # image, but never beyond this longer side (a 4K mask costs far more and adds no detail
    # beyond the detector's own 518 / 384 px output). Quads are then scaled to the source.
    mask_max_side: int = 1024
    min_block_area: float = 5.0e-4  # smallest accepted component, fraction of the mask
    epsilons: tuple[float, ...] = DEFAULT_EPSILONS
    max_area_deviation: float = DEFAULT_MAX_AREA_DEVIATION
    split: SplitConfig = SplitConfig()
    # OCR crop window around each line, in line heights. Must match the recognizer's evaluation
    # window (configs/ocr/base.yaml: data.eval_window), the crops it was selected on.
    ocr_margin_x: float = 0.3
    ocr_margin_y: float = 0.15
    rotated_fallback: bool = True  # paper: retry with the rotated box if checks fail
    try_rotate_180: bool = False  # NOT IN PAPER: last retry reading the block upside down
    # NOT IN PAPER (DEVIATIONS #29): a reading that matches no ICAO layout is retried on the same
    # block with the other line count (2 <-> 3). Notebook 06 showed the aspect rule splitting
    # TD3 blocks into 3 lines under steep perspective: ~2% of MIDV-500 images read as garbage.
    line_count_retry: bool = True
    workers: int = 2  # threads for image pre/post-processing (OpenCV releases the GIL)

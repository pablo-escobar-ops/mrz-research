"""Data validation: block extraction + line splitting on real MIDV-LAIT frames (oracle masks).

The ground-truth MRZ block is rasterised as the detector mask (at the pipeline's mask
resolution), then the real geometry stage runs on the full-resolution frame. This is the
Phase 7 exit criterion (line count correct on >= 99% of e2e-usable images) and the calibration
check of ``SplitParams.height_scale`` (docs/TESTING.md, validation V6).

Needs ``<data>/manifests/midvlait.jsonl`` and ``<data>/raw/midvlait`` (``MRZ_DATA_ROOT``, or
the repository's ``data/``); skipped otherwise. Takes ~30 s on 8 threads.
"""

import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pytest

from mrz.data.imageio import read_bgr
from mrz.data.manifest import e2e_usable, read_manifest
from mrz.data.schema import ManifestRecord
from mrz.geometry.block import block_candidates
from mrz.geometry.lines import split_lines
from mrz.geometry.quads import as_quad, rasterize, reading_axes
from mrz.pipeline.config import PipelineConfig

pytestmark = pytest.mark.data

DATA = Path(os.environ.get("MRZ_DATA_ROOT", Path(__file__).resolve().parents[2] / "data"))
MANIFEST = DATA / "manifests" / "midvlait.jsonl"


def _measure(record: ManifestRecord) -> tuple[int, list[tuple[float, float]]]:
    """Line count, and per line (centre offset, height ratio) in GT line heights."""
    cfg = PipelineConfig()
    image = cv2.cvtColor(read_bgr(DATA / "raw" / record.image_path), cv2.COLOR_BGR2RGB)
    # Same mask size as MrzPipeline (never upsampled) and the inverse of the pixel-centre mapping
    # that BlockCandidates.scaled applies on the way back.
    s = min(1.0, cfg.mask_max_side / max(record.image_width, record.image_height))
    mw, mh = round(record.image_width * s), round(record.image_height * s)
    factor = np.array([mw / record.image_width, mh / record.image_height])
    quad = (as_quad(record.mrz_quad) + 0.5) * factor - 0.5
    candidates = block_candidates(rasterize([quad], mw, mh)).scaled(
        record.image_width / mw, record.image_height / mh
    )
    if candidates.quad is None:  # a failure to count, not a reason to abort the whole run
        return 0, []
    split = split_lines(image, candidates.quad, cfg.split.params())
    stats = []
    if split.n_lines == len(record.lines):
        for predicted, line in zip(split.quads, record.lines, strict=True):
            gt = as_quad(line.quad)
            _, down = reading_axes(gt)
            gt_height = float(((gt[3] - gt[0]) + (gt[2] - gt[1])) @ down / 2)
            height = float(
                ((predicted[3] - predicted[0]) + (predicted[2] - predicted[1])) @ down / 2
            )
            offset = float((predicted.mean(0) - gt.mean(0)) @ down) / gt_height
            stats.append((offset, height / gt_height))
    return split.n_lines, stats


@pytest.mark.skipif(not MANIFEST.is_file(), reason="MIDV-LAIT manifest not available locally")
def test_oracle_masks_give_the_right_lines_on_midvlait() -> None:
    records = [r for r in read_manifest(MANIFEST) if e2e_usable(r)]
    if not (DATA / "raw" / records[0].image_path).is_file():
        pytest.skip("MIDV-LAIT images not available locally")
    with ThreadPoolExecutor(8) as pool:
        results = list(pool.map(_measure, records))
    correct = sum(n == len(r.lines) for (n, _), r in zip(results, records, strict=True))
    stats = np.array([s for _, line_stats in results for s in line_stats])
    # Measured 2026-10-25: 657/657, median offset -0.02, median height ratio 0.986.
    assert correct / len(records) >= 0.99
    assert abs(np.median(stats[:, 0])) <= 0.1
    assert 0.93 <= np.median(stats[:, 1]) <= 1.07

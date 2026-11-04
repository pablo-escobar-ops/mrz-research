"""Locate the MRZ lines of the company images, to build training and test line crops.

Company data usually has the MRZ *text* (from the document database) but not where the lines
are. Each image is localized in one of three ways:

* ``annotated``: the CSV gives the MRZ block corners; the block is split into the known number
  of lines by the pipeline's geometry (no OCR involved).
* ``aligned``: the baseline detector proposes block candidates (quad, rotated box, and both
  read upside down); each is split into the known number of lines and read by the baseline
  recognizer, and the candidate whose reading is closest to the known text wins, if its CER is
  at most ``max_align_cer``. The ground truth only **places** the labels; scores are never
  computed from these readings.
* ``failed``: neither worked. The image still counts in the end-to-end test (which needs only
  the image and the text), but gives no line crops.

Aligned crops can only come from images the baseline already roughly reads, so very hard
images are under-represented in the crop sets; the end-to-end test is not affected. The
report states the shares (NOT IN PAPER; DEVIATIONS #31).
"""

import json
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import cv2
import numpy as np
import numpy.typing as npt

from mrz.data.imageio import read_bgr
from mrz.data.schema import ManifestRecord, MrzLine, QuadT, RecordFlags
from mrz.eval.text_metrics import document_counts
from mrz.geometry.block import rotate_180
from mrz.geometry.lines import split_lines
from mrz.geometry.quads import Quad, as_quad, image_quad, is_inside
from mrz.pipeline.pipeline import Candidate, MrzPipeline
from mrz.private.intake import PrivateSample
from mrz.utils.config import StrictModel
from mrz.utils.logging import get_logger
from mrz.utils.progress import track

logger = get_logger(__name__)

Localization = Literal["annotated", "aligned", "failed"]


class LocalizeConfig(StrictModel):
    """``configs/private/onprem.yaml``: ``localize`` (NOT IN PAPER)."""

    max_align_cer: float = 0.25  # accept an aligned candidate only this close to the known text
    try_rotate_180: bool = True  # also try every candidate read upside down


@dataclass(frozen=True, slots=True)
class Localized:
    """A sample turned into a manifest record, with how its lines were found."""

    record: ManifestRecord
    localization: Localization
    align_cer: float | None  # CER of the chosen baseline reading (aligned only)
    # What was found, also for failures (on-prem viewing, notebook 09 section 5):
    reason: str | None = None  # why it failed, content-free (aggregated in the report)
    block: QuadT | None = None  # the MRZ block used, or the best rejected candidate
    line_quads: tuple[QuadT, ...] = ()
    reading: tuple[str, ...] = ()  # the baseline's reading of that block (MRZ text)


def _tuple(quad: Quad) -> QuadT:
    q = as_quad(quad)
    pts = [(round(float(x), 2), round(float(y), 2)) for x, y in q]
    return (pts[0], pts[1], pts[2], pts[3])


def to_record(
    sample: PrivateSample, block: Quad | None, line_quads: Sequence[Quad]
) -> ManifestRecord:
    """Manifest record of a private sample (placeholder quads when not localized)."""
    w, h = sample.image_width, sample.image_height
    whole = image_quad(w, h)
    quads = list(line_quads) if line_quads else [whole] * len(sample.texts)
    lines = tuple(
        MrzLine(text=text, quad=_tuple(q), cut_off=not is_inside(as_quad(q), w, h))
        for text, q in zip(sample.texts, quads, strict=True)
    )
    return ManifestRecord(
        image_id=f"private/{sample.sample_id}",
        dataset="private",
        split=sample.split,
        sensitivity="private",
        image_path=sample.image_path,
        image_width=w,
        image_height=h,
        doc_id=f"private/{sample.doc_key}",
        doc_type=sample.mrz_format.lower(),
        capture=sample.capture,
        mrz_format=sample.mrz_format,
        doc_quad=_tuple(whole),
        mrz_quad=_tuple(block if block is not None else whole),
        lines=lines,
        flags=RecordFlags(
            doc_fully_visible=False,  # unknown for company photos
            any_line_cut=bool(line_quads) and any(line.cut_off for line in lines),
            format_ok=True,  # validated at intake
            checks_ok=sample.checks_ok,
        ),
    )


def _rgb(path: Path) -> npt.NDArray[np.uint8]:
    return np.asarray(cv2.cvtColor(read_bgr(path), cv2.COLOR_BGR2RGB), dtype=np.uint8)


def localize_sample(
    sample: PrivateSample,
    image: npt.NDArray[np.uint8],
    pipeline: MrzPipeline,
    config: LocalizeConfig,
) -> Localized:
    """Localize one sample (see module docstring)."""
    n = len(sample.texts)
    if sample.mrz_quad is not None:
        block = as_quad(sample.mrz_quad)
        try:
            split = split_lines(image, block, pipeline.config.split.params(), n_lines=n)
        except ValueError:
            reason = "annotated corners: lines could not be split"
            return Localized(to_record(sample, None, []), "failed", None, reason, _tuple(block))
        lines = tuple(_tuple(q) for q in split.quads)
        return Localized(
            to_record(sample, block, split.quads), "annotated", None, None, _tuple(block), lines
        )

    found = pipeline.detect([image])[0]
    blocks: list[tuple[Candidate, Quad]] = []
    for kind, quad in (("quad", found.quad), ("rotated", found.rotated)):
        if quad is not None:
            blocks.append((kind, quad))  # type: ignore[arg-type]
            if config.try_rotate_180:
                blocks.append((f"{kind}_180", rotate_180(quad)))  # type: ignore[arg-type]
    if not blocks:
        return Localized(to_record(sample, None, []), "failed", None, "no MRZ detected")
    readings = [r for r in pipeline.read_blocks(image, blocks, n) if r.failure is None]
    scored = [(document_counts(list(r.lines), list(sample.texts)).cer, r) for r in readings]
    if not scored:
        reason = "detected block could not be split into lines"
        return Localized(to_record(sample, None, []), "failed", None, reason, _tuple(blocks[0][1]))
    cer, best = min(scored, key=lambda s: s[0])
    found_block = None if best.block is None else _tuple(best.block)
    lines = tuple(_tuple(q) for q in best.line_quads)
    if cer > config.max_align_cer or best.block is None:
        reason = f"best reading too far from the label (CER > {config.max_align_cer:g})"
        return Localized(
            to_record(sample, None, []),
            "failed",
            cer,
            reason,
            found_block,
            lines,
            tuple(best.lines),
        )
    return Localized(
        to_record(sample, best.block, best.line_quads),
        "aligned",
        cer,
        None,
        found_block,
        lines,
        tuple(best.lines),
    )


def localize(
    samples: Sequence[PrivateSample],
    images_root: Path,
    pipeline: MrzPipeline,
    config: LocalizeConfig | None = None,
) -> tuple[list[Localized], dict[str, Any]]:
    """Localize every sample; returns results and an aggregate report (safe to transfer)."""
    config = config or LocalizeConfig()
    out = [
        localize_sample(s, _rgb(images_root / s.image_path), pipeline, config)
        for s in track(samples, "localize", len(samples), "img")
    ]
    return out, localization_report(out)


def localization_report(items: Sequence[Localized]) -> dict[str, Any]:
    """Counts of each localization outcome per split, and the alignment-CER distribution."""
    by_split: dict[str, Counter[str]] = {}
    for item in items:
        by_split.setdefault(item.record.split, Counter())[item.localization] += 1
    cers = [i.align_cer for i in items if i.localization == "aligned" and i.align_cer is not None]
    reasons = Counter(i.reason for i in items if i.reason is not None)
    return {
        "images": len(items),
        "by_split": {k: dict(v) for k, v in sorted(by_split.items())},
        "failed_by_reason": dict(reasons.most_common()),
        "aligned_cer_median": float(np.median(cers)) if cers else None,
        "aligned_cer_p90": float(np.percentile(cers, 90)) if cers else None,
    }


def crop_records(items: Sequence[Localized]) -> list[ManifestRecord]:
    """Records whose line quads are real (annotated or aligned): sources of line crops."""
    return [i.record for i in items if i.localization != "failed"]


def detector_records(items: Sequence[Localized]) -> list[ManifestRecord]:
    """Records with annotated MRZ corners: the only valid detector training targets."""
    return [i.record for i in items if i.localization == "annotated"]


def write_localization(items: Sequence[Localized], path: Path) -> None:
    """Per-image localization for the notebook's example gallery (MRZ text: on-prem only)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for item in items:
            row = {
                "image_path": item.record.image_path,
                "split": item.record.split,
                "localization": item.localization,
                "align_cer": item.align_cer,
                "reason": item.reason,
                "block": item.block,
                "line_quads": item.line_quads,
                "texts": [line.text for line in item.record.lines],
                "reading": item.reading,
            }
            fh.write(json.dumps(row) + "\n")


def read_localization(path: Path) -> list[dict[str, Any]]:
    """Rows written by ``write_localization``."""
    with path.open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]

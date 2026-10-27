"""End-to-end MRZ reading: detection -> block -> lines -> OCR (paper, Sec. II-D).

Candidate rule (paper): read the block through its 4-corner quad first. If that reading is not
a complete MRZ with valid check digits, also read it through the rotated bounding box and keep
the better reading. "Better" (NOT IN PAPER): all checks valid, then more valid check digits,
then a parseable layout, then the higher mean character confidence. With ``try_rotate_180``
(NOT IN PAPER) a still-invalid best block is finally read upside down.

Line-count retry (NOT IN PAPER, ``line_count_retry``): the paper picks 2 or 3 lines from the
block's aspect ratio, which fails under steep perspective or a mask that also covers text
above the MRZ (a TD3 block split into 3 garbage lines). A reading whose lines match no ICAO
layout is therefore retried on the same block with the other line count, before moving on to
the next candidate block.

``read_many`` processes a batch of images the way a server or an evaluation would: one batched
detector call, geometry on a thread pool, and one batched OCR call per candidate round, so the
fallback costs OCR time only for the images that need it. ``read`` is the single-image (mobile)
path. Both record per-stage wall-clock times.
"""

import time
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Literal, TypeVar

import cv2
import numpy as np
import numpy.typing as npt

from mrz.core.errors import MrzFormatError
from mrz.core.parse import parse_mrz
from mrz.detect.preprocess import Letterbox, letterbox
from mrz.geometry.block import BlockCandidates, block_candidates, rotate_180
from mrz.geometry.lines import split_lines
from mrz.geometry.quads import Quad
from mrz.geometry.rectify import rectify
from mrz.ocr.codec import CtcCodec, Decoded
from mrz.ocr.preprocess import to_input
from mrz.ocr.wfst_decoder import RegexBiasedDecoder
from mrz.pipeline.backends import Detector, Recognizer
from mrz.pipeline.config import PipelineConfig

T = TypeVar("T")
R = TypeVar("R")

Candidate = Literal["quad", "rotated", "quad_180", "rotated_180"]
# detect_pre: letterbox; detect: detector model; block: mask -> block quads; lines: line
# splitting + OCR crops + normalisation (worker threads); ocr: recognizer model; decode: CTC
# decoding, check digits and the candidate rule.
STAGES = ("detect_pre", "detect", "block", "lines", "ocr", "decode")


@dataclass(frozen=True, slots=True)
class MrzReading:
    """Result for one image.

    Attributes:
        lines: Recognised MRZ lines, top to bottom (empty if nothing was read).
        confidences: Mean character confidence per line.
        candidate: Which block candidate produced ``lines``.
        parsed: Lines match an ICAO layout (line count and lengths).
        valid: Lines parse and every check digit is valid.
        n_valid_checks: Valid check digits (0 if the layout is not recognised).
        block: Block quad in source pixels.
        line_quads: Line quads in source pixels.
        failure: Why nothing was read (``empty_mask``, ``degenerate_block``), else ``None``.
        line_count_retry: The lines come from the line-count retry, not the aspect rule.
    """

    lines: tuple[str, ...] = ()
    confidences: tuple[float, ...] = ()
    candidate: Candidate | None = None
    parsed: bool = False
    valid: bool = False
    n_valid_checks: int = 0
    block: Quad | None = None
    line_quads: tuple[Quad, ...] = ()
    failure: str | None = None
    line_count_retry: bool = False

    def score(self) -> tuple[bool, int, bool, float]:
        """Ranking key of the candidate rule (higher is better)."""
        mean = float(np.mean(self.confidences)) if self.confidences else 0.0
        return self.valid, self.n_valid_checks, self.parsed, mean


@dataclass(slots=True)
class StageTimes:
    """Accumulated wall-clock seconds per stage, and the number of images processed."""

    seconds: dict[str, float] = field(default_factory=lambda: dict.fromkeys(STAGES, 0.0))
    images: int = 0
    ocr_lines: int = 0
    fallbacks: int = 0  # images whose rotated box was read after their 4-corner quad (paper rule)
    line_retries: int = 0  # line-count retries (readings that matched no ICAO layout)

    @contextmanager
    def stage(self, name: str) -> Iterator[None]:
        """Time a block of work under ``name``."""
        start = time.perf_counter()
        try:
            yield
        finally:
            self.seconds[name] = self.seconds.get(name, 0.0) + time.perf_counter() - start

    def per_image_ms(self) -> dict[str, float]:
        """Mean milliseconds per image for each stage, plus ``total``."""
        n = max(1, self.images)
        out = {k: 1000 * v / n for k, v in self.seconds.items()}
        out["total"] = sum(out.values())
        return out


def check_lines(lines: Sequence[str]) -> tuple[bool, bool, int]:
    """``(parsed, all checks valid, number of valid checks)`` of recognised MRZ lines."""
    try:
        record = parse_mrz(lines)
    except MrzFormatError:
        return False, False, 0
    return True, record.is_valid, record.n_valid_checks


@dataclass(slots=True)
class _Job:
    """One candidate block of one image waiting for OCR."""

    image: int
    candidate: Candidate
    block: Quad
    n_lines: int | None = None  # forced line count (line-count retry); None: aspect rule
    line_quads: tuple[Quad, ...] = ()
    inputs: list[npt.NDArray[np.float32]] = field(default_factory=list)
    failure: str | None = None


class MrzPipeline:
    """Detector + geometry + recognizer.

    Args:
        detector: Mask detector backend.
        recognizer: Line recognizer backend.
        config: Pipeline settings.
    """

    def __init__(
        self,
        detector: Detector,
        recognizer: Recognizer,
        config: PipelineConfig | None = None,
        line_decoder: RegexBiasedDecoder | None = None,
    ) -> None:
        self.detector = detector
        self.recognizer = recognizer
        self.config = config or PipelineConfig()
        self.codec = CtcCodec()
        # Regex-biased decoding (notebook 07, DEVIATIONS #30); None: greedy CTC (the default).
        self.line_decoder = line_decoder
        self._split = self.config.split.params()
        spec = recognizer.spec
        # Crop line height so the padded crop is exactly the OCR input height: one resampling.
        self._line_height = max(1, round(spec.height / (1 + 2 * self.config.ocr_margin_y)))
        self._pool = ThreadPoolExecutor(max_workers=max(1, self.config.workers))

    def close(self) -> None:
        """Release the worker threads."""
        self._pool.shutdown(wait=True)

    def __enter__(self) -> "MrzPipeline":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def _map(self, fn: Callable[[T], R], items: Sequence[T]) -> list[R]:
        if len(items) <= 1 or self.config.workers <= 1:
            return [fn(item) for item in items]
        return list(self._pool.map(fn, items))

    # --- stages ---------------------------------------------------------------------------

    def detect(
        self, images: Sequence[npt.NDArray[np.uint8]], times: StageTimes | None = None
    ) -> list[BlockCandidates]:
        """Block candidates in source pixels for each ``(H, W, 3)`` RGB image."""
        times = times or StageTimes()
        size = self.detector.input_size
        with times.stage("detect_pre"):
            boxed = self._map(lambda image: letterbox(image, size), images)
        with times.stage("detect"):
            probs = self.detector(np.stack([b[0] for b in boxed]))
        with times.stage("block"):
            return self._map(lambda i: self._blocks(probs[i], boxed[i][1]), range(len(images)))

    def _blocks(self, prob: npt.NDArray[np.float32], box: Letterbox) -> BlockCandidates:
        cfg = self.config
        inner = prob[
            box.offset_y : box.offset_y + box.height, box.offset_x : box.offset_x + box.width
        ]
        scale = min(1.0, cfg.mask_max_side / max(box.src_width, box.src_height))
        width = max(1, round(box.src_width * scale))
        height = max(1, round(box.src_height * scale))
        if (width, height) != (box.width, box.height):
            inner = np.asarray(
                cv2.resize(
                    np.ascontiguousarray(inner), (width, height), interpolation=cv2.INTER_LINEAR
                ),
                dtype=np.float32,
            )
        mask = np.asarray(inner >= cfg.threshold, dtype=np.uint8)
        candidates = block_candidates(
            mask,
            min_area=max(1, round(cfg.min_block_area * width * height)),
            epsilons=cfg.epsilons,
            max_area_deviation=cfg.max_area_deviation,
        )
        return candidates.scaled(box.src_width / width, box.src_height / height)

    def _prepare(self, job: _Job, image: npt.NDArray[np.uint8]) -> _Job:
        """Split ``job.block`` into lines and build the OCR inputs (runs on worker threads)."""
        cfg = self.config
        try:
            split = split_lines(image, job.block, self._split, job.n_lines)
            crops = [
                rectify(image, quad, self._line_height, cfg.ocr_margin_x, cfg.ocr_margin_y).image
                for quad in split.quads
            ]
        except ValueError:
            job.failure = "degenerate_block"
            return job
        job.line_quads = split.quads
        job.inputs = [to_input(crop, self.recognizer.spec) for crop in crops]
        return job

    def _recognise(self, jobs: list[_Job], times: StageTimes) -> list[MrzReading]:
        inputs = [x for job in jobs for x in job.inputs]
        decoded: list[Decoded] = []
        if inputs:
            with times.stage("ocr"):
                probs = self.recognizer(np.stack(inputs))
            with times.stage("decode"):
                if self.line_decoder is None:
                    decoded = self.codec.decode(probs)
                else:
                    # Each line's grammar comes from its position in the block (geometry only).
                    positions: list[tuple[int, int] | None] = [
                        (i, len(job.inputs)) for job in jobs for i in range(len(job.inputs))
                    ]
                    decoded = self.line_decoder.decode(probs, positions)
            times.ocr_lines += len(inputs)
        readings, start = [], 0
        with times.stage("decode"):
            for job in jobs:
                if job.failure is not None:
                    readings.append(MrzReading(block=job.block, failure=job.failure))
                    continue
                lines = decoded[start : start + len(job.inputs)]
                start += len(job.inputs)
                texts = tuple(d.text for d in lines)
                parsed, valid, n_checks = check_lines(texts)
                readings.append(
                    MrzReading(
                        lines=texts,
                        confidences=tuple(
                            float(np.mean(d.confidences)) if d.confidences else 0.0 for d in lines
                        ),
                        candidate=job.candidate,
                        parsed=parsed,
                        valid=valid,
                        n_valid_checks=n_checks,
                        block=job.block,
                        line_quads=job.line_quads,
                        line_count_retry=job.n_lines is not None,
                    )
                )
        return readings

    # --- public API -----------------------------------------------------------------------

    def read_many(
        self, images: Sequence[npt.NDArray[np.uint8]], times: StageTimes | None = None
    ) -> list[MrzReading]:
        """Read the MRZ of several ``(H, W, 3)`` uint8 RGB images.

        Args:
            images: Full-resolution RGB images.
            times: Accumulates per-stage timings if given.
        """
        times = times if times is not None else StageTimes()
        if not images:
            return []
        candidates = self.detect(images, times)
        # Per image: (candidate, block, forced line count or None for the aspect rule).
        queues: list[list[tuple[Candidate, Quad, int | None]]] = []
        for c in candidates:
            queue: list[tuple[Candidate, Quad, int | None]] = []
            if c.quad is not None:
                queue.append(("quad", c.quad, None))
            if c.rotated is not None and (c.quad is None or self.config.rotated_fallback):
                queue.append(("rotated", c.rotated, None))
            queues.append(queue)
        best: list[MrzReading] = [MrzReading(failure=c.failure or "empty_mask") for c in candidates]
        flipped = [False] * len(images)
        fell_back: set[int] = set()  # images whose rotated box was read after their quad
        while True:
            jobs: list[_Job] = []
            for i, queue in enumerate(queues):
                if best[i].valid:
                    continue
                previous = best[i].block
                if queue:
                    kind, block, n_lines = queue.pop(0)
                    jobs.append(_Job(i, kind, block, n_lines))
                    if kind == "rotated" and n_lines is None and candidates[i].quad is not None:
                        fell_back.add(i)
                elif (
                    self.config.try_rotate_180
                    and not flipped[i]
                    and previous is not None
                    and best[i].candidate in ("quad", "rotated")
                ):
                    flipped[i] = True
                    kind_180: Candidate = (
                        "quad_180" if best[i].candidate == "quad" else "rotated_180"
                    )
                    jobs.append(_Job(i, kind_180, rotate_180(previous)))
            if not jobs:
                break
            with times.stage("lines"):
                jobs = self._map(lambda job: self._prepare(job, images[job.image]), jobs)
            for job, reading in zip(jobs, self._recognise(jobs, times), strict=True):
                current = best[job.image]
                if current.candidate is None or reading.score() > current.score():
                    best[job.image] = reading
                n_split = len(job.line_quads)
                if (
                    self.config.line_count_retry
                    and job.n_lines is None
                    and job.failure is None
                    # A regex-biased decoder makes any split parse (3 lines are forced into TD1
                    # shape), so it needs the stronger signal: valid check digits.
                    and not (reading.valid if self.line_decoder is not None else reading.parsed)
                    and n_split in (2, 3)
                ):
                    # Same block, the other line count: TD1 (3) <-> TD2/TD3 (2).
                    queues[job.image].insert(0, (job.candidate, job.block, 5 - n_split))
                    times.line_retries += 1
        times.fallbacks += len(fell_back)
        times.images += len(images)
        return best

    def read_blocks(
        self,
        image: npt.NDArray[np.uint8],
        blocks: Sequence[tuple[Candidate, Quad]],
        n_lines: int,
        times: StageTimes | None = None,
    ) -> list[MrzReading]:
        """Read given block quads of one image with a fixed line count (one OCR batch).

        Used to align known MRZ texts with an image (``mrz.private.localize``): every block is
        split into ``n_lines`` lines, cropped, recognised and decoded like in ``read_many``.
        """
        times = times if times is not None else StageTimes()
        jobs = [_Job(0, kind, block, n_lines) for kind, block in blocks]
        with times.stage("lines"):
            jobs = self._map(lambda job: self._prepare(job, image), jobs)
        return self._recognise(jobs, times)

    def line_inputs(self, images: Sequence[npt.NDArray[np.uint8]]) -> npt.NDArray[np.float32]:
        """OCR inputs ``(N, 3, H, W)`` of the first-choice candidate of each image.

        Real line crops for recognizer parity checks, quantization checks and latency.

        Raises:
            ValueError: if no image yields a line.
        """
        jobs = []
        for i, c in enumerate(self.detect(images)):
            block = c.quad if c.quad is not None else c.rotated
            if block is not None:
                jobs.append(self._prepare(_Job(i, "quad", block), images[i]))
        inputs = [x for job in jobs for x in job.inputs]
        if not inputs:
            raise ValueError("no MRZ lines found in the given images")
        return np.stack(inputs)

    def read(self, image: npt.NDArray[np.uint8], times: StageTimes | None = None) -> MrzReading:
        """Read the MRZ of one ``(H, W, 3)`` uint8 RGB image."""
        return self.read_many([image], times)[0]

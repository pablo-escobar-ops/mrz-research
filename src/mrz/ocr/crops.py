"""Line-crop cache for OCR training/evaluation on real data (MIDV ground-truth line quads).

Decoding full camera frames on every training step would starve the GPU on Colab's 2 CPUs, so
every ground-truth line is rectified once into a small JPEG. Each crop keeps generous context
around the line (``pad_x``, ``pad_y``) and records where the tight line box lies
(``inner_box``). Training augmentation then samples imprecise crop windows around that box
(``mrz.ocr.augment``), and evaluation uses one fixed window.

Layout of a cache (one directory per dataset)::

    <cache_root>/<dataset>/cache.json        CropCacheConfig used to build it
    <cache_root>/<dataset>/index.jsonl       one LineCrop per line
    <cache_root>/<dataset>/images/*.jpg

Only records with a well-formed MRZ (``flags.format_ok``) are cached. Cut-off lines are cached
too but flagged: the paper removes them for OCR (Sec. II-E), and ``select_crops`` does that.
"""

import hashlib
import json
from collections.abc import Iterable, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2

from mrz.data.imageio import read_bgr
from mrz.data.schema import Capture, Dataset, ManifestRecord, Sensitivity, Split
from mrz.geometry.quads import Quad, as_quad
from mrz.geometry.rectify import quad_size, rectify
from mrz.utils.archive import pack_directory, unpack
from mrz.utils.config import StrictModel
from mrz.utils.logging import get_logger
from mrz.utils.progress import track

logger = get_logger(__name__)

Box = tuple[float, float, float, float]


class CropCacheConfig(StrictModel):
    """How line crops are stored (NOT IN PAPER)."""

    line_height: int = 40  # tight line height in cache px (text stays >= ~1:1 at the 48 px input)
    pad_x: float = 1.0  # stored context left/right, in line heights
    pad_y: float = 0.6  # stored context above/below, in line heights
    jpeg_quality: int = 90
    workers: int = 8  # threads (OpenCV decode/warp release the GIL)


class LineCrop(StrictModel):
    """One cached ground-truth line."""

    crop_id: str
    path: str  # relative to the dataset's cache directory
    text: str
    line_index: int
    inner_box: Box  # tight line box (x0, y0, x1, y1) in crop pixels
    cut_off: bool
    dataset: Dataset
    split: Split
    sensitivity: Sensitivity
    doc_id: str
    doc_type: str
    image_id: str
    capture: Capture
    sequence: str | None
    frame: int | None


def _crop_name(image_id: str, line_index: int) -> str:
    stem = image_id.replace("/", "__")
    digest = hashlib.sha1(image_id.encode("utf-8"), usedforsecurity=False).hexdigest()[:8]
    return f"{stem}_{digest}_{line_index}.jpg"


def _crop_record(
    record: ManifestRecord, raw_root: Path, out_dir: Path, config: CropCacheConfig
) -> list[LineCrop]:
    image = None
    crops = []
    for index, line in enumerate(record.lines):
        name = _crop_name(record.image_id, index)
        target = out_dir / "images" / name
        quad = as_quad(line.quad)
        if image is None and not target.is_file():
            image = read_bgr(raw_root / record.image_path)
        if image is not None:
            try:
                result = rectify(image, quad, config.line_height, config.pad_x, config.pad_y)
            except ValueError:
                logger.warning("skipping degenerate line %d of %s", index, record.image_id)
                continue
            ok, encoded = cv2.imencode(
                ".jpg", result.image, [cv2.IMWRITE_JPEG_QUALITY, config.jpeg_quality]
            )
            if not ok:
                raise RuntimeError(f"JPEG encoding failed for {record.image_id}")
            target.write_bytes(encoded.tobytes())
            inner = result.inner_box
        else:  # already cached: the inner box only depends on the config and the quad
            inner = _inner_box(quad, config)
        crops.append(
            LineCrop(
                crop_id=f"{record.image_id}#{index}",
                path=f"images/{name}",
                text=line.text,
                line_index=index,
                inner_box=inner,
                cut_off=line.cut_off,
                dataset=record.dataset,
                split=record.split,
                sensitivity=record.sensitivity,
                doc_id=record.doc_id,
                doc_type=record.doc_type,
                image_id=record.image_id,
                capture=record.capture,
                sequence=record.sequence,
                frame=record.frame,
            )
        )
    return crops


def _inner_box(quad: Quad, config: CropCacheConfig) -> Box:
    width, height = quad_size(as_quad(quad))
    x0, y0 = config.pad_x * config.line_height, config.pad_y * config.line_height
    return (x0, y0, x0 + config.line_height * width / height, y0 + config.line_height)


def build_crop_cache(
    records: Sequence[ManifestRecord],
    raw_root: Path,
    out_dir: Path,
    config: CropCacheConfig | None = None,
) -> list[LineCrop]:
    """Rectify and store every line of ``records`` under ``out_dir`` (idempotent).

    Existing crops are kept when ``out_dir/cache.json`` matches ``config``; a different config
    raises instead of silently mixing two crop geometries.

    Raises:
        ValueError: if ``out_dir`` holds a cache built with another config.
    """
    config = config or CropCacheConfig()
    (out_dir / "images").mkdir(parents=True, exist_ok=True)
    meta = out_dir / "cache.json"
    if meta.is_file():
        previous = CropCacheConfig.model_validate_json(meta.read_text(encoding="utf-8"))
        if previous.model_dump(exclude={"workers"}) != config.model_dump(exclude={"workers"}):
            raise ValueError(f"{out_dir} was built with {previous}; delete it to rebuild")
    meta.write_text(config.model_dump_json(indent=2), encoding="utf-8")

    usable = [r for r in records if r.flags.format_ok]
    with ThreadPoolExecutor(max_workers=config.workers) as pool:
        results = pool.map(lambda r: _crop_record(r, raw_root, out_dir, config), usable)
        crops = [c for batch in track(results, out_dir.name, len(usable), "img") for c in batch]
    write_index(crops, out_dir / "index.jsonl")
    logger.info(
        "%s: %d line crops from %d of %d records", out_dir, len(crops), len(usable), len(records)
    )
    return crops


def write_index(crops: Iterable[LineCrop], path: Path) -> None:
    """Write a crop index as JSON Lines (atomically)."""
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        for crop in crops:
            fh.write(crop.model_dump_json() + "\n")
    tmp.replace(path)


def read_index(cache_dir: Path) -> list[LineCrop]:
    """Read ``cache_dir/index.jsonl``."""
    with (cache_dir / "index.jsonl").open(encoding="utf-8") as fh:
        return [LineCrop.model_validate_json(line) for line in fh if line.strip()]


def read_cache_config(cache_dir: Path) -> CropCacheConfig:
    """The config a cache was built with."""
    return CropCacheConfig.model_validate(json.loads((cache_dir / "cache.json").read_text("utf-8")))


def select_crops(
    crops: Iterable[LineCrop],
    splits: Sequence[Split] | None = None,
    include_cut_off: bool = False,
    clip_frame_stride: int = 1,
) -> list[LineCrop]:
    """Filter a crop index.

    Args:
        crops: Crop index rows.
        splits: Keep only these splits (all if None).
        include_cut_off: Keep lines that are not fully inside the image (paper: removed).
        clip_frame_stride: Keep every n-th frame of a video clip, by frame order within the clip
            (near-duplicate sub-sampling, NOT IN PAPER). Other captures are always kept.
    """
    if clip_frame_stride < 1:
        raise ValueError("clip_frame_stride must be >= 1")
    kept = [
        c
        for c in crops
        if (splits is None or c.split in splits) and (include_cut_off or not c.cut_off)
    ]
    if clip_frame_stride == 1:
        return kept
    frames: dict[str, list[int]] = {}
    for c in kept:
        if c.capture == "clip" and c.sequence is not None and c.frame is not None:
            frames.setdefault(c.sequence, []).append(c.frame)
    keep_frames = {seq: set(sorted(set(fs))[::clip_frame_stride]) for seq, fs in frames.items()}
    return [
        c
        for c in kept
        if c.capture != "clip"
        or c.sequence is None
        or c.frame is None
        or c.frame in keep_frames[c.sequence]
    ]


def archive_cache(cache_dir: Path, archive_dir: Path) -> Path:
    """Pack a crop cache into ``archive_dir/<dataset>.tar`` (persistent storage, e.g. Drive)."""
    return pack_directory(cache_dir, archive_dir / f"{cache_dir.name}.tar")


def restore_cache(name: str, crops_root: Path, archive_dir: Path) -> Path:
    """Unpack ``archive_dir/<name>.tar`` into ``crops_root`` unless the cache is already there.

    Raises:
        FileNotFoundError: if neither the cache nor its archive exists.
    """
    cache_dir = crops_root / name
    if (cache_dir / "index.jsonl").is_file():
        logger.info("crop cache %s already present", cache_dir)
        return cache_dir
    archive = archive_dir / f"{name}.tar"
    if not archive.is_file():
        raise FileNotFoundError(f"no crop cache for {name}: build it with notebook 02 first")
    unpack(archive, crops_root)
    return cache_dir

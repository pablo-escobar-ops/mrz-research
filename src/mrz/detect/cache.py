"""Downscaled image cache for detector training and evaluation.

Camera frames are up to 4K; decoding them on every step would starve the GPU on Colab's 2 CPUs.
Every detection-usable image is therefore resized once so its longer side is ``max_side``
(above both model inputs, 518 and 384) and stored as JPEG, with its MRZ block quad in cache
pixels. Masks are not stored: they are rasterised from the quad after augmentation
(``mrz.detect.augment``), which keeps image and target exactly aligned.

The cache is derived from the raw archives and lives only on the VM disk: ``ensure_cache``
builds it at session start (JPEGs are decoded at reduced scale, so this takes minutes). It is
not stored on Drive, where it would duplicate the raw images.

Layout of a cache (one directory per dataset)::

    <cache_root>/<dataset>/cache.json        DetCacheConfig used to build it
    <cache_root>/<dataset>/index.jsonl       one DetSample per image
    <cache_root>/<dataset>/images/*.jpg

Evaluation compares masks at cache resolution, not at the original one (DEVIATIONS #17).
"""

import hashlib
from collections.abc import Iterable, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from mrz.data.imageio import read_bgr_reduced
from mrz.data.manifest import detection_usable, e2e_usable, read_manifest, subsample_clips
from mrz.data.prepare import DatasetName, restore_raw
from mrz.data.schema import Capture, Dataset, ManifestRecord, QuadT, Sensitivity, Split
from mrz.utils.config import StrictModel
from mrz.utils.logging import get_logger
from mrz.utils.progress import track
from mrz.utils.provenance import fingerprint, write_sidecar

logger = get_logger(__name__)


class DetCacheConfig(StrictModel):
    """How detector images are stored (NOT IN PAPER)."""

    max_side: int = 640  # longer image side in cache px (>= both model inputs)
    jpeg_quality: int = 90
    workers: int = 8  # threads (OpenCV decode/resize release the GIL)


class DetSample(StrictModel):
    """One cached image with its detection target."""

    image_id: str
    path: str  # relative to the dataset's cache directory
    width: int
    height: int
    mrz_quad: QuadT  # MRZ block in cache pixels (may extend beyond the image)
    e2e_usable: bool  # no MRZ line cut off by the frame
    dataset: Dataset
    split: Split
    sensitivity: Sensitivity
    doc_id: str
    doc_type: str
    capture: Capture
    sequence: str | None
    frame: int | None
    mrz_format: str | None


def cache_size(width: int, height: int, max_side: int) -> tuple[int, int]:
    """Cached ``(width, height)`` of a source image (downscale only)."""
    scale = min(1.0, max_side / max(width, height))
    return max(1, round(width * scale)), max(1, round(height * scale))


def _file_name(image_id: str) -> str:
    stem = image_id.replace("/", "__")
    digest = hashlib.sha1(image_id.encode("utf-8"), usedforsecurity=False).hexdigest()[:8]
    return f"{stem}_{digest}.jpg"


def _cache_record(
    record: ManifestRecord, raw_root: Path, out_dir: Path, config: DetCacheConfig
) -> DetSample:
    width, height = cache_size(record.image_width, record.image_height, config.max_side)
    name = _file_name(record.image_id)
    target = out_dir / "images" / name
    if not target.is_file():
        image, factor = read_bgr_reduced(
            raw_root / record.image_path,
            max(record.image_width, record.image_height),
            config.max_side,
        )
        expected = (-(-record.image_height // factor), -(-record.image_width // factor))
        if image.shape[:2] != expected:
            raise ValueError(f"{record.image_id}: image size differs from the manifest")
        if (width, height) != (image.shape[1], image.shape[0]):
            image = np.asarray(
                cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA), np.uint8
            )
        ok, encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, config.jpeg_quality])
        if not ok:
            raise RuntimeError(f"JPEG encoding failed for {record.image_id}")
        target.write_bytes(encoded.tobytes())
    sx, sy = width / record.image_width, height / record.image_height
    q = [(round(x * sx, 2), round(y * sy, 2)) for x, y in record.mrz_quad]
    return DetSample(
        image_id=record.image_id,
        path=f"images/{name}",
        width=width,
        height=height,
        mrz_quad=(q[0], q[1], q[2], q[3]),
        e2e_usable=e2e_usable(record),
        dataset=record.dataset,
        split=record.split,
        sensitivity=record.sensitivity,
        doc_id=record.doc_id,
        doc_type=record.doc_type,
        capture=record.capture,
        sequence=record.sequence,
        frame=record.frame,
        mrz_format=record.mrz_format,
    )


def build_det_cache(
    records: Sequence[ManifestRecord],
    raw_root: Path,
    out_dir: Path,
    config: DetCacheConfig | None = None,
) -> list[DetSample]:
    """Resize and store every detection-usable image of ``records`` (idempotent).

    Existing images are kept when ``out_dir/cache.json`` matches ``config``; a different config
    raises instead of silently mixing two resolutions.

    Raises:
        ValueError: if ``out_dir`` holds a cache built with another config.
    """
    config = config or DetCacheConfig()
    (out_dir / "images").mkdir(parents=True, exist_ok=True)
    meta = out_dir / "cache.json"
    if meta.is_file():
        previous = DetCacheConfig.model_validate_json(meta.read_text(encoding="utf-8"))
        if previous.model_dump(exclude={"workers"}) != config.model_dump(exclude={"workers"}):
            raise ValueError(f"{out_dir} was built with {previous}; delete it to rebuild")
    meta.write_text(config.model_dump_json(indent=2), encoding="utf-8")

    usable = [r for r in records if detection_usable(r)]
    with ThreadPoolExecutor(max_workers=config.workers) as pool:
        results = pool.map(lambda r: _cache_record(r, raw_root, out_dir, config), usable)
        samples = list(track(results, out_dir.name, len(usable), "img"))
    write_index(samples, out_dir / "index.jsonl")
    logger.info("%s: %d of %d records cached", out_dir, len(samples), len(records))
    return samples


def write_index(samples: Iterable[DetSample], path: Path) -> None:
    """Write a cache index as JSON Lines (atomically)."""
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        for sample in samples:
            fh.write(sample.model_dump_json() + "\n")
    tmp.replace(path)


def read_index(cache_dir: Path) -> list[DetSample]:
    """Read ``cache_dir/index.jsonl``."""
    with (cache_dir / "index.jsonl").open(encoding="utf-8") as fh:
        return [DetSample.model_validate_json(line) for line in fh if line.strip()]


def select_samples(
    samples: Iterable[DetSample],
    splits: Sequence[Split] | None = None,
    clip_frame_stride: int = 1,
    include_templates: bool = False,
) -> list[DetSample]:
    """Filter a cache index.

    Args:
        samples: Index rows.
        splits: Keep only these splits (all if None).
        clip_frame_stride: Keep every n-th frame of a video clip (NOT IN PAPER).
        include_templates: Keep the flat template images (MIDV-2020 only; the paper's 28,949
            training images exclude them).
    """
    kept = [
        s
        for s in samples
        if (splits is None or s.split in splits) and (include_templates or s.capture != "template")
    ]
    return subsample_clips(kept, clip_frame_stride)


def ensure_cache(
    name: DatasetName,
    cache_root: Path,
    raw_root: Path,
    raw_archives: Path,
    manifests_dir: Path,
    config: DetCacheConfig | None = None,
) -> Path:
    """The detector cache of a dataset on local disk, built from the raw data if missing.

    The cache is derived data and is not stored on Drive (it would duplicate the raw archive):
    the raw archive is unpacked to ``raw_root`` (``mrz.data.prepare.restore_raw``) and the
    images listed in ``manifests_dir/<name>.jsonl`` are resized into ``cache_root/<name>``.
    With reduced JPEG decoding this takes a few minutes per session for MIDV-2020.

    Returns:
        ``cache_root/<name>``.
    """
    cache_dir = cache_root / name
    if (cache_dir / "index.jsonl").is_file():
        logger.info("detector cache %s already present", cache_dir)
        return cache_dir
    restore_raw(name, raw_root, raw_archives)
    manifest = manifests_dir / f"{name}.jsonl"
    config = config or DetCacheConfig()
    build_det_cache(read_manifest(manifest), raw_root, cache_dir, config)
    # The cache is rebuilt every session: pin the manifest and code it was built from.
    write_sidecar(
        cache_dir / "index.jsonl",
        {"manifest": fingerprint(manifest), "config": config.model_dump(mode="json")},
    )
    return cache_dir

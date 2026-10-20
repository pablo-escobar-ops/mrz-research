"""MIDV-LAIT (test set): 180 documents x 20 frames; only documents with an MRZ are used.

Server layout (kept as-is under ``<raw_root>/midvlait/``)::

    <doc>/<doc>.png                       template image
    <doc>/<doc>.png.json                  template fields: {"fields": [{name: {quad, value}}]}
    <doc>/<doc>_images/NNNNNN.jpg         frames
    <doc>/<doc>_groundtruth/NNNNNN.jpg.json   {"quad": [[x,y]*4], "ideal_size": [w, h]}

MRZ lines are the template fields named ``mrz_p1``, ``mrz_p2`` (and ``mrz_p3`` for TD1).
"""

import json
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Literal

from mrz.data.datasets.common import template_from_lines
from mrz.data.ftp import FtpClient
from mrz.data.imageio import image_size
from mrz.data.records import TemplateMrz, build_record
from mrz.data.schema import ManifestRecord
from mrz.geometry.quads import Quad, rect_to_quad, rect_to_quad_ccw
from mrz.utils.logging import get_logger
from mrz.utils.progress import track

logger = get_logger(__name__)

NAME: Literal["midvlait"] = "midvlait"
REMOTE_ROOT = "/midv-lait/dataset"


def _line_quad(rect: list[float]) -> Quad:
    """Quad of an MRZ line rectangle ``[x, y, w, h]`` in reading order.

    A rectangle taller than wide holds a vertical line: on portrait templates (e.g.
    ``irq_passport_05``) the MRZ is rotated 90 degrees counter-clockwise and reads bottom to top.
    """
    x, y, w, h = rect
    return rect_to_quad_ccw(x, y, w, h) if h > w else rect_to_quad(x, y, w, h)


def parse_template(
    fields_json: dict[str, object], width: float, height: float
) -> TemplateMrz | None:
    """MRZ lines from a LAIT template annotation, or None if the document has no MRZ."""
    fields = {k: v for entry in fields_json["fields"] for k, v in entry.items()}  # type: ignore[attr-defined]
    rects = [
        (str(spec["value"]), spec["quad"])
        for name, spec in fields.items()
        if name.startswith("mrz_")
    ]
    if not rects:
        return None
    rotated = all(h > w for _, (_, _, w, h) in rects)
    lines = [(text, _line_quad(rect)) for text, rect in rects]
    return template_from_lines(width, height, lines, rotated_ccw=rotated)


def _download_document(doc: str, root: Path) -> bool:
    """Fetch one document if it has an MRZ (own FTP connection). Returns True if it has one."""
    client = FtpClient()
    remote = f"{REMOTE_ROOT}/{doc}"
    try:
        template_json = root / doc / f"{doc}.png.json"
        if not template_json.is_file():
            template_json.parent.mkdir(parents=True, exist_ok=True)
            template_json.write_bytes(client.read_bytes(f"{remote}/{doc}.png.json"))
        fields = json.loads(template_json.read_text(encoding="utf-8"))
        if not any(k.startswith("mrz_") for e in fields["fields"] for k in e):
            return False
        client.download(f"{remote}/{doc}.png", root / doc / f"{doc}.png")
        for sub in (f"{doc}_images", f"{doc}_groundtruth"):
            for name in client.list_names(f"{remote}/{sub}"):
                client.download(f"{remote}/{sub}/{name}", root / doc / sub / name)
        return True
    finally:
        client.close()


def download(raw_root: Path, workers: int = 4) -> Path:
    """Download all MRZ-bearing LAIT documents. Idempotent; returns the dataset directory.

    The dataset is ~3,800 small files, so per-file FTP round trips dominate; documents are
    fetched in parallel over ``workers`` connections.
    """
    root = raw_root / NAME
    lister = FtpClient()
    try:
        docs = lister.list_names(REMOTE_ROOT)
    finally:
        lister.close()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = pool.map(lambda doc: _download_document(doc, root), docs)
        has_mrz = list(track(results, "midvlait documents", total=len(docs), unit="doc"))
    logger.info("midvlait: %d of %d documents have an MRZ", sum(has_mrz), len(docs))
    return root


def build_records(raw_root: Path) -> Iterator[ManifestRecord]:
    """Manifest rows for every downloaded frame of an MRZ-bearing LAIT document."""
    root = raw_root / NAME
    for doc_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        doc = doc_dir.name
        template_image = doc_dir / f"{doc}.png"
        if not template_image.is_file():
            continue  # no MRZ (template JSON only) or incomplete download
        width, height = image_size(template_image)
        fields = json.loads((doc_dir / f"{doc}.png.json").read_text(encoding="utf-8"))
        template = parse_template(fields, width, height)
        if template is None:
            continue
        doc_type = doc.rsplit("_", 1)[0]
        for gt_path in sorted((doc_dir / f"{doc}_groundtruth").glob("*.json")):
            image_path = doc_dir / f"{doc}_images" / gt_path.name.removesuffix(".json")
            if not image_path.is_file():
                continue
            gt = json.loads(gt_path.read_text(encoding="utf-8"))
            if "ideal_size" in gt and tuple(gt["ideal_size"]) != (width, height):
                logger.warning(
                    "%s: ideal_size %s != template %s", gt_path, gt["ideal_size"], (width, height)
                )
            img_w, img_h = image_size(image_path)
            yield build_record(
                template=template,
                doc_quad=gt["quad"],
                image_id=f"{NAME}/{doc}/{image_path.stem}",
                dataset=NAME,
                image_path=image_path.relative_to(raw_root).as_posix(),
                image_width=img_w,
                image_height=img_h,
                doc_id=f"{NAME}/{doc}",
                doc_type=doc_type,
                capture="frame",
                sequence=doc,
                frame=int(image_path.stem),
            )

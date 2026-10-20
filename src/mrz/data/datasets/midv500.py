"""MIDV-500 (test set): 15 MRZ-bearing document types x 10 videos x 30 frames = 4,500 images.

Each archive ``XX_type.zip`` holds ``videos/`` (skipped), ``images/`` (TIFF frames + template)
and ``ground_truth/``. Frames and the template are re-encoded to JPEG (q95) on extraction to
cut disk usage ~10x. Local layout under ``<raw_root>/midv500/``::

    XX_type/images/XX_type.jpg                 template
    XX_type/images/<CC>/<CC>XX_NN.jpg          frames (CC: condition + device code)
    XX_type/ground_truth/XX_type.json          template fields {fieldNN: {value, quad}}
    XX_type/ground_truth/<CC>/<CC>XX_NN.json   {"quad": [[x,y]*4]}

Template fields are unnamed (``field01``...); MRZ lines are recognized by their content.
"""

import json
import zipfile
from collections.abc import Iterator
from pathlib import Path
from typing import Literal

from mrz.data.datasets.common import looks_like_mrz_line, template_from_lines
from mrz.data.ftp import FtpClient, parse_md5_list
from mrz.data.imageio import decode_to_jpeg, image_size
from mrz.data.records import TemplateMrz, build_record
from mrz.data.schema import ManifestRecord
from mrz.geometry.quads import as_quad
from mrz.utils.logging import get_logger
from mrz.utils.progress import track

logger = get_logger(__name__)

NAME: Literal["midv500"] = "midv500"
REMOTE_ROOT = "/midv-500"

# Verified by scanning every template (2026-10): the 14 passports carry a TD3 MRZ and
# 15_deu_id_old a TD2 MRZ; 15 x 300 frames = 4,500 images, matching the paper's Table I.
# 26_hrv_drvlic has a single 30-char driving-licence line, which is not an ICAO MRZ.
MRZ_DOCUMENTS: tuple[str, ...] = (
    "05_aze_passport",
    "06_bra_passport",
    "11_cze_passport",
    "15_deu_id_old",
    "16_deu_passport_new",
    "17_deu_passport_old",
    "18_dza_passport",
    "25_grc_passport",
    "27_hrv_passport",
    "28_hun_passport",
    "32_lva_passport",
    "34_mda_passport",
    "41_srb_passport",
    "45_ukr_passport",
    "46_ury_passport",
)


def parse_template(
    fields_json: dict[str, dict[str, object]], width: float, height: float
) -> TemplateMrz | None:
    """MRZ lines from a MIDV-500 template annotation, or None if it has none."""
    lines = [
        (str(spec["value"]), as_quad(spec["quad"]))  # type: ignore[arg-type]
        for spec in fields_json.values()
        if isinstance(spec, dict) and looks_like_mrz_line(str(spec.get("value", "")))
    ]
    return template_from_lines(width, height, lines) if lines else None


def _extract_archive(zip_path: Path, root: Path, jpeg_quality: int) -> int:
    count = 0
    with zipfile.ZipFile(zip_path) as archive:
        members = archive.infolist()
        for info in track(members, f"extract {zip_path.name}", unit="file", leave=False):
            name = info.filename
            if info.is_dir() or "/videos/" in name:
                continue
            if "/ground_truth/" in name and name.endswith(".json"):
                target = root / name
                if not target.is_file():
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_bytes(archive.read(info))
                    count += 1
            elif "/images/" in name and name.lower().endswith((".tif", ".tiff")):
                target = (root / name).with_suffix(".jpg")
                if not target.is_file():
                    jpeg, _, _ = decode_to_jpeg(archive.read(info), jpeg_quality)
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_bytes(jpeg)
                    count += 1
    return count


def download(
    raw_root: Path,
    client: FtpClient | None = None,
    documents: tuple[str, ...] = MRZ_DOCUMENTS,
    keep_archives: bool = False,
    jpeg_quality: int = 95,
) -> Path:
    """Download, verify (MD5) and extract the MRZ-bearing archives. Idempotent."""
    client = client or FtpClient()
    root = raw_root / NAME
    archives = raw_root / "_archives" / NAME
    try:
        md5 = parse_md5_list(client.read_bytes(f"{REMOTE_ROOT}/md5.txt").decode("utf-8"))
        for doc in track(documents, "midv500 documents", unit="doc"):
            done_marker = root / doc / ".extracted"
            if done_marker.is_file():
                continue
            zip_path = client.download(
                f"{REMOTE_ROOT}/dataset/{doc}.zip", archives / f"{doc}.zip", md5.get(f"{doc}.zip")
            )
            n = _extract_archive(zip_path, root, jpeg_quality)
            done_marker.touch()
            if not keep_archives:
                zip_path.unlink()
            logger.info("midv500: %s extracted (%d files)", doc, n)
    finally:
        client.close()
    return root


def build_records(raw_root: Path) -> Iterator[ManifestRecord]:
    """Manifest rows for every extracted frame of the MRZ-bearing document types."""
    root = raw_root / NAME
    for doc_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        doc = doc_dir.name
        template_json = doc_dir / "ground_truth" / f"{doc}.json"
        template_image = doc_dir / "images" / f"{doc}.jpg"
        if not (template_json.is_file() and template_image.is_file()):
            continue
        width, height = image_size(template_image)
        template = parse_template(
            json.loads(template_json.read_text(encoding="utf-8")), width, height
        )
        if template is None:
            continue
        doc_type = doc.split("_", 1)[1]
        for gt_path in sorted((doc_dir / "ground_truth").glob("*/*.json")):
            image_path = doc_dir / "images" / gt_path.parent.name / f"{gt_path.stem}.jpg"
            if not image_path.is_file():
                continue
            gt = json.loads(gt_path.read_text(encoding="utf-8"))
            img_w, img_h = image_size(image_path)
            clip = gt_path.parent.name  # e.g. "TA": condition + device
            yield build_record(
                template=template,
                doc_quad=gt["quad"],
                image_id=f"{NAME}/{doc}/{gt_path.stem}",
                dataset=NAME,
                image_path=image_path.relative_to(raw_root).as_posix(),
                image_width=img_w,
                image_height=img_h,
                doc_id=f"{NAME}/{doc}",
                doc_type=doc_type,
                capture="frame",
                sequence=f"{doc}/{clip}",
                frame=int(gt_path.stem.rsplit("_", 1)[1]),
            )

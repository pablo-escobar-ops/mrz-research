"""MIDV-2020 (train/val): 4 passport types x 100 unique documents, several capture types.

Each part is a tar holding ``images/`` and VIA v2 ``annotations/``. Only the MRZ-bearing
passport types are extracted, by streaming the tar (no archive stored on disk). Local layout
under ``<raw_root>/midv2020/<part>/``::

    templates/annotations/<type>.json      fields incl. mrz_line0/1 (rect, value) per NN.jpg
    templates/images/<type>/NN.jpg
    photo|scan_upright|scan_rotated/annotations/<type>.json     doc_quad polygon per NN.jpg
    photo|scan_upright|scan_rotated/images/<type>/NN.jpg
    clips/annotations/<type>/NN.json       doc_quad polygon per frame file name
    clips/images/<type>/NN/FFFFFF.jpg

Document ``NN`` of a type is the same physical document in every part, so ``doc_id`` is
``midv2020/<type>/NN`` throughout (the split key).
"""

import json
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any, Literal, cast

from mrz.data.datasets.common import template_from_lines
from mrz.data.ftp import FtpClient, parse_md5_list
from mrz.data.imageio import image_size
from mrz.data.records import TemplateMrz, build_record
from mrz.data.schema import Capture, ManifestRecord
from mrz.geometry.quads import Quad, as_quad, image_quad, rect_to_quad
from mrz.utils.logging import get_logger

logger = get_logger(__name__)

NAME: Literal["midv2020"] = "midv2020"
REMOTE_ROOT = "/midv-2020"

# Verified from the template annotations (2026-10): only these types have mrz_line0/1
# (ID cards are captured front-side only). 4 x 100 = 400 unique documents (paper Table I).
MRZ_DOC_TYPES: tuple[str, ...] = ("aze_passport", "grc_passport", "lva_passport", "srb_passport")
PARTS: tuple[str, ...] = ("templates", "photo", "scan_upright", "scan_rotated", "clips")
_SINGLE_FILE_PARTS: dict[str, Capture] = {
    "photo": "photo",
    "scan_upright": "scan_upright",
    "scan_rotated": "scan_rotated",
}


def _wanted(doc_types: Sequence[str]):  # type: ignore[no-untyped-def]
    def want(name: str) -> bool:
        parts = name.split("/")
        if parts[0] == "annotations" and len(parts) >= 2:
            return parts[1].removesuffix(".json") in doc_types
        return parts[0] == "images" and len(parts) >= 3 and parts[1] in doc_types

    return want


def download(
    raw_root: Path,
    client: FtpClient | None = None,
    parts: Sequence[str] = PARTS,
    doc_types: Sequence[str] = MRZ_DOC_TYPES,
) -> Path:
    """Stream each part's tar from the server and extract the MRZ document types. Idempotent."""
    client = client or FtpClient()
    root = raw_root / NAME
    try:
        md5 = parse_md5_list(client.read_bytes(f"{REMOTE_ROOT}/md5.txt").decode("utf-8"))
        for part in parts:
            done_marker = root / part / ".extracted"
            if done_marker.is_file():
                continue
            (root / part).mkdir(parents=True, exist_ok=True)
            logger.info("midv2020: streaming %s.tar (this can take a while)", part)
            client.stream_tar_members(
                f"{REMOTE_ROOT}/dataset/{part}.tar",
                root / part,
                _wanted(doc_types),
                md5.get(f"{part}.tar"),
            )
            done_marker.touch()
    finally:
        client.close()
    return root


def _via_entries(path: Path) -> Iterator[dict[str, Any]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    yield from data["_via_img_metadata"].values()


def _region(entry: dict[str, Any], field: str) -> dict[str, Any] | None:
    for region in entry["regions"]:
        if region["region_attributes"].get("field_name") == field:
            return cast(dict[str, Any], region)
    return None


def _shape_to_quad(shape: dict[str, Any]) -> Quad:
    if shape["name"] == "rect":
        return rect_to_quad(shape["x"], shape["y"], shape["width"], shape["height"])
    if shape["name"] == "polygon":
        return as_quad(list(zip(shape["all_points_x"], shape["all_points_y"], strict=True)))
    raise ValueError(f"unsupported VIA shape: {shape['name']}")


def load_templates(root: Path, doc_type: str) -> dict[str, TemplateMrz]:
    """``{"NN": TemplateMrz}`` for one document type (needs template images for their size)."""
    templates: dict[str, TemplateMrz] = {}
    for entry in _via_entries(root / "templates" / "annotations" / f"{doc_type}.json"):
        number = Path(entry["filename"]).stem
        image = root / "templates" / "images" / doc_type / entry["filename"]
        lines = []
        for region in entry["regions"]:
            name = region["region_attributes"].get("field_name", "")
            if name.startswith("mrz_line"):
                lines.append(
                    (
                        str(region["region_attributes"]["value"]),
                        _shape_to_quad(region["shape_attributes"]),
                    )
                )
        if lines and image.is_file():
            width, height = image_size(image)
            templates[number] = template_from_lines(width, height, lines)
    return templates


def build_records(
    raw_root: Path, doc_types: Sequence[str] = MRZ_DOC_TYPES
) -> Iterator[ManifestRecord]:
    """Manifest rows for templates, photos, scans and clip frames of the MRZ document types."""
    root = raw_root / NAME
    for doc_type in doc_types:
        templates = load_templates(root, doc_type)
        for number, template in sorted(templates.items()):
            image_path = root / "templates" / "images" / doc_type / f"{number}.jpg"
            yield _record(
                raw_root,
                template,
                image_quad(template.width, template.height),
                image_path,
                doc_type,
                number,
                "template",
            )

        for part, capture in _SINGLE_FILE_PARTS.items():
            annotations = root / part / "annotations" / f"{doc_type}.json"
            if not annotations.is_file():
                continue
            for entry in _via_entries(annotations):
                number = Path(entry["filename"]).stem
                region = _region(entry, "doc_quad")
                image_path = root / part / "images" / doc_type / entry["filename"]
                if region is None or number not in templates or not image_path.is_file():
                    continue
                yield _record(
                    raw_root,
                    templates[number],
                    _shape_to_quad(region["shape_attributes"]),
                    image_path,
                    doc_type,
                    number,
                    capture,
                )

        for annotations in sorted((root / "clips" / "annotations" / doc_type).glob("*.json")):
            number = annotations.stem
            if number not in templates:
                continue
            for entry in _via_entries(annotations):
                region = _region(entry, "doc_quad")
                image_path = root / "clips" / "images" / doc_type / number / entry["filename"]
                if region is None or not image_path.is_file():
                    continue
                yield _record(
                    raw_root,
                    templates[number],
                    _shape_to_quad(region["shape_attributes"]),
                    image_path,
                    doc_type,
                    number,
                    "clip",
                    sequence=f"{doc_type}/{number}",
                    frame=int(Path(entry["filename"]).stem),
                )


def _record(
    raw_root: Path,
    template: TemplateMrz,
    doc_quad: Quad,
    image_path: Path,
    doc_type: str,
    number: str,
    capture: Capture,
    sequence: str | None = None,
    frame: int | None = None,
) -> ManifestRecord:
    width, height = image_size(image_path)
    rel = image_path.relative_to(raw_root).as_posix()
    return build_record(
        template=template,
        doc_quad=doc_quad,
        image_id=f"{NAME}/{rel.split('/', 1)[1].rsplit('.', 1)[0]}",
        dataset=NAME,
        image_path=rel,
        image_width=width,
        image_height=height,
        doc_id=f"{NAME}/{doc_type}/{number}",
        doc_type=doc_type,
        capture=capture,
        sequence=sequence,
        frame=frame,
    )

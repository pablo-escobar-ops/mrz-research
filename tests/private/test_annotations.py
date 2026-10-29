import csv
from pathlib import Path

import cv2
import pytest
from pydantic import ValidationError

from mrz.private.annotations import (
    Annotation,
    AnnotationStore,
    apply_annotations,
    format_quad,
    read_annotations,
)
from mrz.private.collect import document_id
from mrz.private.intake import IntakeConfig, document_split, intake
from pipeline_fakes import VALID, page

QUAD = ((40.0, 60.0), (860.0, 60.0), (860.0, 120.0), (40.0, 120.0))
# Same passport, but the label server had the document number wrong (and its check digit).
WRONG = (VALID[0], "L898902D46UTO7408122F1204159ZE184226B<<<<<10")


def row(image: str = "a.jpg", lines: tuple[str, ...] = VALID, split: str = "train") -> dict:
    doc, _ = document_id(lines, image.split(".")[0])
    return {
        "image_path": image,
        "doc_id": doc,
        "mrz_line1": lines[0],
        "mrz_line2": lines[1],
        "mrz_line3": "",
        "capture": "",
        "mrz_quad": "",
        "split": split,
        "image_id": image.split(".")[0],
    }


def done(image: str = "a.jpg", **kw) -> Annotation:
    return Annotation(image_path=image, status="done", lines=kw.pop("lines", VALID), **kw)


def test_annotation_validation() -> None:
    assert done(mrz_quad=QUAD).mrz_quad == QUAD
    with pytest.raises(ValidationError, match="no ICAO layout"):
        done(lines=(VALID[0], VALID[1][:-1]))
    with pytest.raises(ValidationError, match="alphabet"):
        done(lines=(VALID[0].lower(), VALID[1]))
    with pytest.raises(ValidationError, match="reason"):
        Annotation(image_path="a.jpg", status="excluded")
    # Flagged reviews are drafts: any text is kept.
    assert Annotation(image_path="a.jpg", status="flagged", lines=("P<",)).lines == ("P<",)


def test_store_roundtrip_last_write_wins_and_remove(tmp_path: Path) -> None:
    path = tmp_path / "reviews.jsonl"
    store = AnnotationStore(path)
    store.put(done("b\\x.jpg"))
    store.put(done("a.jpg"))
    store.put(done("a.jpg", mrz_quad=QUAD, capture="scan_upright"))
    again = read_annotations(path)
    assert list(again) == ["a.jpg", "b/x.jpg"]  # sorted, forward slashes
    assert again["a.jpg"].mrz_quad == QUAD and again["a.jpg"].updated
    assert AnnotationStore(path).get("b/x.jpg") is not None
    store.remove("b/x.jpg")
    assert list(read_annotations(path)) == ["a.jpg"]
    assert not (tmp_path / "reviews.jsonl.part").exists()


def test_apply_annotations_overlays_quads_texts_and_exclusions() -> None:
    cfg = IntakeConfig()
    rows = [row("a.jpg"), row("b.jpg"), row("c.jpg"), row("d.jpg")]
    reviews = {
        "a.jpg": done("a.jpg", mrz_quad=QUAD, capture="scan_upright"),
        "b.jpg": Annotation(image_path="b.jpg", status="excluded", reason="no_mrz"),
        "c.jpg": Annotation(image_path="c.jpg", status="flagged", mrz_quad=QUAD),
        "gone.jpg": done("gone.jpg"),
    }
    out, report = apply_annotations(rows, reviews, cfg)
    assert [r["image_path"] for r in out] == ["a.jpg", "c.jpg", "d.jpg"]
    assert out[0]["mrz_quad"] == "40.00 60.00 860.00 60.00 860.00 120.00 40.00 120.00"
    assert out[0]["capture"] == "scan_upright" and out[0]["doc_id"] == rows[0]["doc_id"]
    assert out[1] == rows[2]  # flagged: unchanged
    assert report == {
        "done": 1,  # gone.jpg is not in the CSV: counted under not_in_csv only
        "flagged": 1,
        "excluded": 1,
        "quad_applied": 1,
        "text_applied": 0,
        "doc_id_applied": 0,
        "not_in_csv": 1,
    }


def test_corrected_text_moves_a_derived_document_id_and_its_split() -> None:
    cfg = IntakeConfig()
    wrong = row("a.jpg", WRONG, split=document_split(document_id(WRONG, "a")[0], cfg))
    out, report = apply_annotations([wrong], {"a.jpg": done("a.jpg")}, cfg)
    right_doc, _ = document_id(VALID, "a")
    assert out[0]["mrz_line2"] == VALID[1] and out[0]["doc_id"] == right_doc
    assert out[0]["split"] == document_split(right_doc, cfg)
    assert report["text_applied"] == 1 and report["doc_id_applied"] == 1
    # A company-given document id is never touched.
    given = {**wrong, "doc_id": "COMPANY-42"}
    out, report = apply_annotations([given], {"a.jpg": done("a.jpg")}, cfg)
    assert out[0]["doc_id"] == "COMPANY-42" and out[0]["split"] == given["split"]
    assert report["doc_id_applied"] == 0


def test_intake_applies_reviews(tmp_path: Path) -> None:
    images = tmp_path / "images"
    images.mkdir()
    rows = []
    for k in range(30):  # enough documents for a train/val/test split
        name = f"img{k}.jpg"
        cv2.imwrite(str(images / name), page())
        rows.append({**row(name), "doc_id": f"DOC-{k}", "split": ""})
    csv_path = tmp_path / "dataset.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    store = AnnotationStore(tmp_path / "reviews.jsonl")
    store.put(done("img0.jpg", mrz_quad=QUAD))
    store.put(Annotation(image_path="img1.jpg", status="excluded", reason="unreadable"))

    result = intake(csv_path, images, IntakeConfig(), store.path)
    by_path = {s.image_path: s for s in result.samples}
    assert by_path["img0.jpg"].mrz_quad == QUAD and "img1.jpg" not in by_path
    assert result.report["rows"] == 30 and result.report["usable_images"] == 29
    assert result.report["excluded_rows"] == {"excluded in review": 1}
    assert result.report["review"]["quad_applied"] == 1
    assert result.report["with_mrz_quad"] == 1
    # Without a review file, intake reads the CSV as before.
    plain = intake(csv_path, images, IntakeConfig(), tmp_path / "missing.jsonl")
    assert "review" not in plain.report and plain.report["usable_images"] == 30


def test_format_quad_round_trips_through_intake_parsing() -> None:
    from mrz.private.intake import _parse_quad

    assert _parse_quad(format_quad(QUAD)) == QUAD

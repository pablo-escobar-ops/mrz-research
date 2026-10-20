from pathlib import Path

import numpy as np
import pytest

from mrz.data import manifest as mf
from mrz.data.records import TemplateMrz, build_record
from mrz.data.schema import ManifestRecord
from mrz.geometry.quads import rect_to_quad

TD3 = (
    "P<UTOERIKSSON<<ANNA<MARIA<<<<<<<<<<<<<<<<<<<",
    "L898902C36UTO7408122F1204159ZE184226B<<<<<10",
)
TEMPLATE = TemplateMrz(
    width=1000,
    height=700,
    texts=TD3,
    quads=(rect_to_quad(50, 580, 900, 30), rect_to_quad(50, 630, 900, 30)),
)


def make(doc_id: str = "d1", doc_quad=None, image_id: str = "img", **kw) -> ManifestRecord:  # type: ignore[no-untyped-def]
    # Default: document is the template scaled 2x and shifted by (100, 50).
    quad = doc_quad if doc_quad is not None else [[100, 50], [2100, 50], [2100, 1450], [100, 1450]]
    return build_record(
        template=kw.pop("template", TEMPLATE),
        doc_quad=quad,
        image_id=image_id,
        dataset="midv2020",
        image_path=f"midv2020/{image_id}.jpg",
        image_width=kw.pop("image_width", 2200),
        image_height=kw.pop("image_height", 1500),
        doc_id=doc_id,
        doc_type="utopia_passport",
        capture="photo",
        **kw,
    )


def test_build_record_projects_lines_and_block() -> None:
    record = make()
    np.testing.assert_allclose(
        record.lines[0].quad, [[200, 1210], [2000, 1210], [2000, 1270], [200, 1270]], atol=0.01
    )
    # Block spans both lines plus 0.35 * mean line height (30 template px) above and below.
    block = np.asarray(record.mrz_quad)
    assert block[0, 1] == pytest.approx(50 + 2 * (580 - 0.35 * 30))
    assert block[2, 1] == pytest.approx(50 + 2 * (660 + 0.35 * 30))
    assert record.mrz_format == "TD3"
    assert record.flags.format_ok and record.flags.checks_ok
    assert record.flags.doc_fully_visible and not record.flags.any_line_cut
    assert record.texts == list(TD3)


def test_cut_off_lines_and_partial_documents_are_flagged() -> None:
    record = make(image_height=1250)  # bottom of the document (and line 2) out of frame
    assert not record.flags.doc_fully_visible
    assert [line.cut_off for line in record.lines] == [True, True]
    assert record.flags.any_line_cut
    assert not mf.e2e_usable(record)
    assert mf.detection_usable(record)


def test_malformed_text_is_flagged_not_raised() -> None:
    bad = TemplateMrz(1000, 700, (TD3[0][:43], TD3[1]), TEMPLATE.quads)
    record = make(template=bad)
    assert record.mrz_format is None
    assert not record.flags.format_ok
    assert not mf.detection_usable(record)


def test_manifest_roundtrip(tmp_path: Path) -> None:
    records = [make(image_id=f"i{i}") for i in range(3)]
    path = tmp_path / "m.jsonl"
    assert mf.write_manifest(records, path) == 3
    assert mf.read_manifest(path) == records
    assert len(mf.file_sha256(path)) == 64


def test_assign_splits_is_document_level_and_deterministic() -> None:
    records = [make(doc_id=f"doc{d}", image_id=f"doc{d}_{f}") for d in range(20) for f in range(3)]
    split_a = mf.assign_splits(records, val_fraction=0.25, seed=7)
    split_b = mf.assign_splits(list(reversed(records)), val_fraction=0.25, seed=7)
    by_id_a = {r.image_id: r.split for r in split_a}
    assert by_id_a == {r.image_id: r.split for r in split_b}
    val_docs = {r.doc_id for r in split_a if r.split == "val"}
    assert len(val_docs) == 5
    mf.check_no_leakage(split_a)
    assert mf.assign_splits(records, 0.25, seed=8) != split_a  # seed matters


def test_leakage_is_detected() -> None:
    a = make(doc_id="same", image_id="a").model_copy(update={"split": "train"})
    b = make(doc_id="same", image_id="b").model_copy(update={"split": "test"})
    with pytest.raises(ValueError, match="span several splits"):
        mf.check_no_leakage([a, b])


def test_summary_counts() -> None:
    records = mf.with_split([make(image_id="a"), make(image_id="b", image_height=1250)], "test")
    summary = mf.summarize(records)
    assert summary["images"] == 2
    assert summary["documents"] == 1
    assert summary["e2e_usable"] == 1
    assert summary["lines_cut_off"] == 2
    assert summary["by_split"] == {"test": 2}

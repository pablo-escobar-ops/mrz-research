"""Dataset parsers on miniature trees mirroring the real server formats (observed 2026-10)."""

import json
from pathlib import Path

import cv2
import numpy as np

from mrz.data.datasets import midv500, midv2020, midvlait

L1 = "P<UTOERIKSSON<<ANNA<MARIA<<<<<<<<<<<<<<<<<<<"
L2 = "L898902C36UTO7408122F1204159ZE184226B<<<<<10"
FRAME_QUAD = [[100, 50], [2100, 50], [2100, 1450], [100, 1450]]  # template (1000x700) x2 + shift


def _image(path: Path, width: int, height: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), np.zeros((height, width, 3), dtype=np.uint8))


def _json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


def _assert_projected(record) -> None:  # type: ignore[no-untyped-def]
    assert record.texts == [L1, L2]
    np.testing.assert_allclose(record.lines[0].quad[0], [200, 1210], atol=0.01)
    assert record.mrz_format == "TD3"
    assert record.flags.checks_ok


def test_midv500(tmp_path: Path) -> None:
    doc = tmp_path / "midv500" / "05_aze_passport"
    _image(doc / "images" / "05_aze_passport.jpg", 1000, 700)
    _image(doc / "images" / "TA" / "TA05_07.jpg", 2200, 1500)
    _json(
        doc / "ground_truth" / "05_aze_passport.json",
        {
            "field01": {"value": "Erika", "quad": [[1, 1], [9, 1], [9, 9], [1, 9]]},
            # Deliberately listed bottom line first: parsers must order lines by position.
            "field18": {"value": L2, "quad": [[50, 630], [950, 630], [950, 660], [50, 660]]},
            "field17": {"value": L1, "quad": [[50, 580], [950, 580], [950, 610], [50, 610]]},
            "photo": {"quad": [[1, 1], [9, 1], [9, 9], [1, 9]]},
        },
    )
    _json(doc / "ground_truth" / "TA" / "TA05_07.json", {"quad": FRAME_QUAD})
    (record,) = list(midv500.build_records(tmp_path))
    _assert_projected(record)
    assert record.image_path == "midv500/05_aze_passport/images/TA/TA05_07.jpg"
    assert (record.doc_id, record.sequence, record.frame) == (
        "midv500/05_aze_passport",
        "05_aze_passport/TA",
        7,
    )


def test_midvlait(tmp_path: Path) -> None:
    doc = tmp_path / "midvlait" / "tun_passport_01"
    _image(doc / "tun_passport_01.png", 1000, 700)
    _image(doc / "tun_passport_01_images" / "000013.jpg", 2200, 1500)
    _json(
        doc / "tun_passport_01.png.json",
        {
            "fields": [
                {"type": {"quad": [1, 1, 5, 5], "script": "latin", "value": "P"}},
                {"mrz_p1": {"quad": [50, 580, 900, 30], "script": "latin", "value": L1}},
                {"mrz_p2": {"quad": [50, 630, 900, 30], "script": "latin", "value": L2}},
            ]
        },
    )
    _json(
        doc / "tun_passport_01_groundtruth" / "000013.jpg.json",
        {"quad": FRAME_QUAD, "ideal_size": [1000, 700], "width_mm": 125},
    )
    # A document without MRZ: template JSON only (that's all the downloader fetches for it).
    _json(tmp_path / "midvlait" / "tha_id_01" / "tha_id_01.png.json", {"fields": []})
    (record,) = list(midvlait.build_records(tmp_path))
    _assert_projected(record)
    assert record.doc_type == "tun_passport"
    assert record.frame == 13


def _via(entries: dict[str, list[dict[str, object]]]) -> dict[str, object]:
    return {
        "_via_settings": {},
        "_via_attributes": {},
        "_via_img_metadata": {
            f"{name}123": {"filename": name, "size": 123, "regions": regions, "file_attributes": {}}
            for name, regions in entries.items()
        },
    }


def _rect_region(field: str, x: int, y: int, w: int, h: int, value: str) -> dict[str, object]:
    return {
        "shape_attributes": {"name": "rect", "x": x, "y": y, "width": w, "height": h},
        "region_attributes": {"field_name": field, "value": value},
    }


def _quad_region(quad: list[list[int]]) -> dict[str, object]:
    return {
        "shape_attributes": {
            "name": "polygon",
            "all_points_x": [p[0] for p in quad],
            "all_points_y": [p[1] for p in quad],
        },
        "region_attributes": {"field_name": "doc_quad"},
    }


def test_midv2020(tmp_path: Path) -> None:
    root = tmp_path / "midv2020"
    t = "aze_passport"
    _image(root / "templates" / "images" / t / "05.jpg", 1000, 700)
    _json(
        root / "templates" / "annotations" / f"{t}.json",
        _via(
            {
                "05.jpg": [
                    _rect_region("mrz_line1", 50, 630, 900, 30, L2),
                    _rect_region("mrz_line0", 50, 580, 900, 30, L1),
                    _rect_region("surname", 1, 1, 5, 5, "ERIKSSON"),
                ]
            }
        ),
    )
    _image(root / "photo" / "images" / t / "05.jpg", 2200, 1500)
    _json(
        root / "photo" / "annotations" / f"{t}.json", _via({"05.jpg": [_quad_region(FRAME_QUAD)]})
    )
    _image(root / "clips" / "images" / t / "05" / "000007.jpg", 2200, 1500)
    _json(
        root / "clips" / "annotations" / t / "05.json",
        _via({"000007.jpg": [_quad_region(FRAME_QUAD)], "000013.jpg": [_quad_region(FRAME_QUAD)]}),
    )

    records = {r.capture: r for r in midv2020.build_records(tmp_path, doc_types=(t,))}
    assert set(records) == {"template", "photo", "clip"}  # 000013.jpg image missing -> skipped
    assert {r.doc_id for r in records.values()} == {"midv2020/aze_passport/05"}
    _assert_projected(records["photo"])
    _assert_projected(records["clip"])
    assert records["clip"].sequence == "aze_passport/05"
    assert records["clip"].frame == 7
    np.testing.assert_allclose(records["template"].lines[0].quad[0], [50, 580])
    assert records["template"].flags.doc_fully_visible

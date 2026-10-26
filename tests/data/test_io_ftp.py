from pathlib import Path

import cv2
import numpy as np
import pytest

from mrz.data.datasets.common import looks_like_mrz_line
from mrz.data.datasets.midv2020 import _wanted
from mrz.data.ftp import _safe_join, parse_md5_list
from mrz.data.imageio import decode_to_jpeg, image_size, read_bgr, read_bgr_reduced


@pytest.mark.parametrize("ext", [".jpg", ".png", ".tif"])
def test_image_size_from_header(tmp_path: Path, ext: str) -> None:
    path = tmp_path / f"img{ext}"
    cv2.imwrite(str(path), np.zeros((37, 81, 3), dtype=np.uint8))
    assert image_size(path) == (81, 37)


def test_image_size_progressive_jpeg(tmp_path: Path) -> None:
    path = tmp_path / "p.jpg"
    cv2.imwrite(str(path), np.zeros((20, 30, 3), np.uint8), [cv2.IMWRITE_JPEG_PROGRESSIVE, 1])
    assert image_size(path) == (30, 20)


@pytest.mark.parametrize(
    ("orientation", "big_endian"), [(1, False), (3, True), (6, False), (8, True)]
)
def test_image_size_applies_exif_orientation(
    tmp_path: Path, orientation: int, big_endian: bool
) -> None:
    from PIL import Image

    path = tmp_path / "o.jpg"
    exif = Image.Exif()
    exif[0x0112] = orientation
    exif.endian = ">" if big_endian else "<"
    Image.new("RGB", (30, 20)).save(path, exif=exif.tobytes())
    expected = (20, 30) if orientation in (5, 6, 7, 8) else (30, 20)
    assert image_size(path) == expected
    height, width = read_bgr(path).shape[:2]  # the size every consumer of the manifest decodes
    assert (width, height) == expected


@pytest.mark.parametrize(
    ("ext", "minimum", "factor"),
    [(".jpg", 640, 4), (".jpg", 1000, 2), (".jpg", 300, 8), (".jpg", 3000, 1), (".png", 300, 1)],
)
def test_read_bgr_reduced(tmp_path: Path, ext: str, minimum: int, factor: int) -> None:
    path = tmp_path / f"r{ext}"
    ys, xs = np.mgrid[0:1500, 0:2600]
    cv2.imwrite(str(path), np.stack([xs % 256, ys % 256, (xs // 10) % 256], 2).astype(np.uint8))
    image, got = read_bgr_reduced(path, 2600, minimum)
    assert got == factor
    assert image.shape == (-(-1500 // factor), -(-2600 // factor), 3)
    assert max(image.shape[:2]) >= min(minimum, 2600)


def test_read_bgr_reduced_applies_exif_orientation(tmp_path: Path) -> None:
    from PIL import Image

    path = tmp_path / "o.jpg"
    exif = Image.Exif()
    exif[0x0112] = 6
    Image.new("RGB", (1600, 800)).save(path, exif=exif.tobytes())
    image, factor = read_bgr_reduced(path, 1600, 400)
    assert factor == 4 and image.shape[:2] == (400, 200)  # upright: 800 x 1600 / 4


def test_decode_to_jpeg() -> None:
    ok, png = cv2.imencode(".png", np.full((10, 12, 3), 128, np.uint8))
    assert ok
    jpeg, width, height = decode_to_jpeg(png.tobytes())
    assert (width, height) == (12, 10)
    assert jpeg[:2] == b"\xff\xd8"
    with pytest.raises(ValueError):
        decode_to_jpeg(b"not an image")


def test_parse_md5_list() -> None:
    text = (
        "752dc7770ef555d4e16273045c2f1726  clips.tar\n"
        "ABCDEF0123456789abcdef0123456789 *dataset/x.zip\n\n"
    )
    assert parse_md5_list(text) == {
        "clips.tar": "752dc7770ef555d4e16273045c2f1726",
        "x.zip": "abcdef0123456789abcdef0123456789",
    }


def test_safe_join_refuses_traversal(tmp_path: Path) -> None:
    assert _safe_join(tmp_path, "images/a/00.jpg") == (tmp_path / "images/a/00.jpg").resolve()
    with pytest.raises(ValueError):
        _safe_join(tmp_path, "../evil.txt")


def test_midv2020_member_filter() -> None:
    want = _wanted(("aze_passport",))
    assert want("annotations/aze_passport.json")
    assert want("annotations/aze_passport/05.json")
    assert want("images/aze_passport/05/000001.jpg")
    assert not want("images/alb_id/05.jpg")
    assert not want("annotations/alb_id.json")
    assert not want("video/aze_passport/05.mp4")


def test_looks_like_mrz_line() -> None:
    assert looks_like_mrz_line("P<UTOERIKSSON<<ANNA<MARIA<<<<<<<<<<<<<<<<<<<")
    assert not looks_like_mrz_line("ERIKSSON")
    assert not looks_like_mrz_line("AB<CD")
    assert not looks_like_mrz_line("p<utoeriksson<<anna<maria<<<<<<<<<<<<<<<<<<<")

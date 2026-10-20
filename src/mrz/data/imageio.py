"""Image file helpers."""

import struct
from pathlib import Path

import cv2
import numpy as np
import numpy.typing as npt

_PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
# JPEG start-of-frame markers that carry the image size (excludes DHT/JPG/DAC: C4, C8, CC).
_SOF_MARKERS = frozenset(
    {0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7, 0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF}
)


def image_size(path: Path) -> tuple[int, int]:
    """``(width, height)`` of a JPEG or PNG read from its header (no decoding).

    Falls back to decoding with OpenCV for other formats.

    Raises:
        ValueError: if the file cannot be read as an image.
    """
    with path.open("rb") as fh:
        head = fh.read(32)
        if head.startswith(_PNG_SIGNATURE):
            width, height = struct.unpack(">II", head[16:24])
            return int(width), int(height)
        if head[:2] == b"\xff\xd8":
            fh.seek(2)
            size = _jpeg_size(fh.read())
            if size is not None:
                return size
    image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if image is None:
        raise ValueError(f"cannot read image: {path}")
    return int(image.shape[1]), int(image.shape[0])


def _jpeg_size(data: bytes) -> tuple[int, int] | None:
    i = 0
    while i + 9 < len(data):
        if data[i] != 0xFF:
            i += 1
            continue
        marker = data[i + 1]
        if marker == 0xFF:  # fill byte
            i += 1
            continue
        if marker in (0xD8, 0x01) or 0xD0 <= marker <= 0xD7:  # SOI / TEM / RSTn carry no length
            i += 2
            continue
        (length,) = struct.unpack(">H", data[i + 2 : i + 4])
        if marker in _SOF_MARKERS:
            height, width = struct.unpack(">HH", data[i + 5 : i + 9])
            return int(width), int(height)
        i += 2 + length
    return None


def read_bgr(path: Path) -> npt.NDArray[np.uint8]:
    """Read an image as BGR uint8.

    Raises:
        ValueError: if the file cannot be decoded.
    """
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"cannot read image: {path}")
    return np.asarray(image, dtype=np.uint8)


def decode_to_jpeg(data: bytes, quality: int = 95) -> tuple[bytes, int, int]:
    """Decode any OpenCV-readable image bytes and re-encode them as JPEG.

    Returns:
        JPEG bytes, width and height.

    Raises:
        ValueError: if the bytes cannot be decoded or encoded.
    """
    image = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("cannot decode image bytes")
    ok, encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise ValueError("JPEG encoding failed")
    return encoded.tobytes(), int(image.shape[1]), int(image.shape[0])

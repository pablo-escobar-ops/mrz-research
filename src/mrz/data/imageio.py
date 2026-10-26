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
_APP1 = 0xE1
_EXIF_HEADER = b"Exif\x00\x00"
_ORIENTATION_TAG = 0x0112
# EXIF orientations that turn the stored image by 90° (width and height swap when displayed).
_TRANSPOSED_ORIENTATIONS = frozenset({5, 6, 7, 8})


def image_size(path: Path) -> tuple[int, int]:
    """``(width, height)`` of a JPEG or PNG read from its header (no decoding).

    The size is that of the *displayed* image: the JPEG EXIF orientation is applied, as
    `read_bgr` (OpenCV) and annotation tools do. MIDV-2020 phone photos are stored landscape
    with orientation 6 and annotated in the upright portrait frame. Falls back to decoding with
    OpenCV for other formats.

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
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)  # applies the orientation, like read_bgr
    if image is None:
        raise ValueError(f"cannot read image: {path}")
    return int(image.shape[1]), int(image.shape[0])


def _exif_orientation(segment: bytes) -> int | None:
    """EXIF orientation (1-8) from an APP1 segment payload, or ``None`` if absent/malformed."""
    if not segment.startswith(_EXIF_HEADER):
        return None
    tiff = segment[len(_EXIF_HEADER) :]
    order = {b"II": "<", b"MM": ">"}.get(tiff[:2])
    if order is None or len(tiff) < 8:
        return None
    (ifd,) = struct.unpack(order + "I", tiff[4:8])
    if ifd + 2 > len(tiff):
        return None
    (count,) = struct.unpack(order + "H", tiff[ifd : ifd + 2])
    for k in range(count):
        entry = ifd + 2 + 12 * k
        if entry + 12 > len(tiff):
            return None
        tag, _type, _n, value = struct.unpack(order + "HHIH", tiff[entry : entry + 10])
        if tag == _ORIENTATION_TAG:
            return int(value)
    return None


def _jpeg_size(data: bytes) -> tuple[int, int] | None:
    orientation = None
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
        if marker == _APP1 and orientation is None:
            orientation = _exif_orientation(data[i + 4 : i + 2 + length])
        if marker in _SOF_MARKERS:
            height, width = struct.unpack(">HH", data[i + 5 : i + 9])
            if orientation in _TRANSPOSED_ORIENTATIONS:
                width, height = height, width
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


_REDUCED_FLAGS = {
    8: cv2.IMREAD_REDUCED_COLOR_8,
    4: cv2.IMREAD_REDUCED_COLOR_4,
    2: cv2.IMREAD_REDUCED_COLOR_2,
}
_JPEG_SUFFIXES = frozenset({".jpg", ".jpeg"})


def read_bgr_reduced(
    path: Path, longer_side: int, min_longer_side: int
) -> tuple[npt.NDArray[np.uint8], int]:
    """Read a JPEG decoded directly at 1/2, 1/4 or 1/8 scale, when that is still large enough.

    libjpeg scales during the DCT, which is several times faster than a full decode followed by
    a resize (8 MP frame to a 640 px cache: 7.6 vs 29.5 ms). The EXIF orientation is applied, as
    in ``read_bgr``. Other formats, and images too small to reduce, are decoded at full size.

    Args:
        path: Image file.
        longer_side: The image's longer side (displayed orientation, e.g. from the manifest).
        min_longer_side: The decoded longer side must stay at least this large.

    Returns:
        BGR uint8 image and the reduction factor (1, 2, 4 or 8). Its size is
        ``ceil(full size / factor)``.

    Raises:
        ValueError: if the file cannot be decoded.
    """
    if path.suffix.lower() in _JPEG_SUFFIXES:
        for factor, flag in _REDUCED_FLAGS.items():
            if longer_side / factor >= min_longer_side:
                image = cv2.imread(str(path), flag)
                if image is None:
                    raise ValueError(f"cannot read image: {path}")
                return np.asarray(image, dtype=np.uint8), factor
    return read_bgr(path), 1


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

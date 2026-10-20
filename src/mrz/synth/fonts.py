"""OCR-B font acquisition.

The font is **not** vendored in this repository. ``ensure_ocrb`` downloads the CTAN package
``ocr-b-outline`` (Z. Wagner's OpenType conversion of N. Schwarz's METAFONT OCR-B) into a cache
directory and verifies its checksum.

Licence note: the package README says the files may be used "without limitation", but the
original METAFONT notice reads "given to free non commercial use". The font is only used to
render *training images*; it is not shipped in the deployed model. Confirm that this is
acceptable for your organisation before using it in a commercial product.
"""

import hashlib
import io
import urllib.request
import zipfile
from pathlib import Path

from mrz.utils.logging import get_logger

logger = get_logger(__name__)

OCRB_URL = "https://mirrors.ctan.org/fonts/ocr-b-outline.zip"
OCRB_SHA256 = "2e625b468d92849071a2ec7debe8a8fe47cdf6f4ea8117e350f093ed32b90617"  # 2026-10
# Optical sizes shipped by the package; the 10 pt design is the reference glyph set.
OCRB_FILES = ("ocrb10.otf", "ocrb9.otf", "ocrb8.otf")


def ensure_ocrb(cache_dir: Path, files: tuple[str, ...] = OCRB_FILES) -> list[Path]:
    """Return local paths of the OCR-B OpenType files, downloading them once if needed.

    Raises:
        RuntimeError: if the downloaded archive's checksum does not match.
    """
    targets = [cache_dir / name for name in files]
    if all(t.is_file() for t in targets):
        return targets
    logger.info("downloading OCR-B fonts from %s", OCRB_URL)
    with urllib.request.urlopen(OCRB_URL, timeout=120) as response:
        payload = response.read()
    digest = hashlib.sha256(payload).hexdigest()
    if digest != OCRB_SHA256:
        raise RuntimeError(f"OCR-B archive checksum mismatch: {digest}")
    cache_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        for target in targets:
            target.write_bytes(archive.read(f"ocr-b-outline/opentype/{target.name}"))
    return targets

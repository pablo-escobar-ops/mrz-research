"""Shared OCR test fixtures: tiny synthetic MIDV-like records with images on disk."""

from collections.abc import Callable
from pathlib import Path

import cv2
import numpy as np
import pytest

from mrz.data.records import TemplateMrz, build_record
from mrz.data.schema import ManifestRecord
from mrz.geometry.quads import rect_to_quad

TD3 = (
    "P<UTOERIKSSON<<ANNA<MARIA<<<<<<<<<<<<<<<<<<<",
    "L898902C36UTO7408122F1204159ZE184226B<<<<<10",
)


def _write_record(tmp_path: Path, image_id: str, frame: int, height: int = 1500) -> ManifestRecord:
    template = TemplateMrz(
        width=1000,
        height=700,
        texts=TD3,
        quads=(rect_to_quad(50, 580, 900, 30), rect_to_quad(50, 630, 900, 30)),
    )
    rel = f"midv2020/{image_id}.jpg"
    path = tmp_path / "raw" / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), np.full((height, 2200, 3), 180, np.uint8))
    return build_record(
        template=template,
        doc_quad=[[100, 50], [2100, 50], [2100, 1450], [100, 1450]],
        image_id=image_id,
        dataset="midv2020",
        image_path=rel,
        image_width=2200,
        image_height=height,
        doc_id="doc1",
        doc_type="utopia_passport",
        capture="clip",
        sequence="clip1",
        frame=frame,
    )


@pytest.fixture
def write_record() -> Callable[..., ManifestRecord]:
    """Factory: write a grey 2200 x ``height`` frame and return its TD3 clip-frame record."""
    return _write_record

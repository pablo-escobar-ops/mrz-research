import cv2
import numpy as np
import pytest

from mrz.detect.cache import (
    DetCacheConfig,
    build_det_cache,
    cache_size,
    read_index,
    select_samples,
)


def test_cache_size_only_downscales() -> None:
    assert cache_size(2200, 1500, 640) == (640, 436)
    assert cache_size(1500, 2200, 640) == (436, 640)
    assert cache_size(300, 200, 640) == (300, 200)


def test_build_select_and_rebuild(tmp_path, write_record) -> None:  # type: ignore[no-untyped-def]
    records = [write_record(tmp_path, f"f{i}", i) for i in range(4)]
    records[0] = records[0].model_copy(update={"split": "val"})
    records.append(write_record(tmp_path, "cut", 9, height=1300))  # last line cut off
    template = write_record(tmp_path, "tpl", 0).model_copy(update={"capture": "template"})
    records.append(template)
    config = DetCacheConfig(workers=2)
    samples = build_det_cache(records, tmp_path / "raw", tmp_path / "cache", config)
    assert len(samples) == 6
    assert read_index(tmp_path / "cache") == samples

    first = samples[0]
    image = cv2.imread(str(tmp_path / "cache" / first.path))
    assert image.shape == (436, 640, 3) == (first.height, first.width, 3)
    scale = 640 / 2200
    expected = np.asarray(records[0].mrz_quad) * [scale, 436 / 1500]
    np.testing.assert_allclose(np.asarray(first.mrz_quad), expected, atol=0.01)
    assert first.e2e_usable and not samples[4].e2e_usable

    assert [s.image_id for s in select_samples(samples, splits=["val"])] == ["f0"]
    assert "tpl" not in {s.image_id for s in select_samples(samples)}
    assert "tpl" in {s.image_id for s in select_samples(samples, include_templates=True)}
    assert {s.frame for s in select_samples(samples, clip_frame_stride=2)} == {0, 2, 9}

    # Rebuilding is idempotent; a different resolution is refused.
    assert build_det_cache(records, tmp_path / "raw", tmp_path / "cache", config) == samples
    with pytest.raises(ValueError, match="delete it"):
        build_det_cache(records, tmp_path / "raw", tmp_path / "cache", DetCacheConfig(max_side=512))


def test_malformed_records_are_skipped(tmp_path, write_record) -> None:  # type: ignore[no-untyped-def]
    record = write_record(tmp_path, "f0", 0)
    bad = record.model_copy(update={"flags": record.flags.model_copy(update={"format_ok": False})})
    assert build_det_cache([bad], tmp_path / "raw", tmp_path / "cache") == []

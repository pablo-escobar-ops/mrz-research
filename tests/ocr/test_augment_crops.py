import cv2
import numpy as np
import pytest

from mrz.ocr.augment import CropAugConfig, WindowConfig, augment_crop, crop_window
from mrz.ocr.crops import CropCacheConfig, build_crop_cache, read_index, select_crops


def _crop_image() -> tuple[np.ndarray, tuple[float, float, float, float]]:
    image = np.full((80, 600, 3), 200, np.uint8)
    return image, (40.0, 20.0, 560.0, 60.0)  # 40 px tall line with 40/20 px context


def test_fixed_window() -> None:
    image, box = _crop_image()
    out = crop_window(image, box, WindowConfig(margin_x=(0.5, 0.5), margin_y=(0.25, 0.25)))
    assert out.shape == (60, 560, 3)  # 40 + 2*10, 520 + 2*20


def test_window_is_clipped_to_the_image() -> None:
    image, box = _crop_image()
    out = crop_window(image, box, WindowConfig(margin_x=(5.0, 5.0), margin_y=(5.0, 5.0)))
    assert out.shape == image.shape


def test_augmentation_is_seeded() -> None:
    image, box = _crop_image()
    a = augment_crop(image, box, CropAugConfig(), np.random.default_rng(1))
    b = augment_crop(image, box, CropAugConfig(), np.random.default_rng(1))
    np.testing.assert_array_equal(a, b)
    assert a.dtype == np.uint8 and a.ndim == 3


def test_crop_cache_build_and_select(tmp_path, write_record) -> None:  # type: ignore[no-untyped-def]
    records = [write_record(tmp_path, f"f{i}", i) for i in range(4)]
    records.append(write_record(tmp_path, "cut", 9, height=1300))  # only line 2 cut off
    config = CropCacheConfig(workers=2)
    crops = build_crop_cache(records, tmp_path / "raw", tmp_path / "cache", config)
    assert len(crops) == 10
    assert read_index(tmp_path / "cache") == crops
    first = cv2.imread(str(tmp_path / "cache" / crops[0].path))
    # Line: 1800 x 60 px in the image -> 40 px tall, 1200 px wide, plus padding.
    assert first.shape[0] == round(40 * (1 + 2 * config.pad_y))
    assert crops[0].inner_box == pytest.approx((40.0, 24.0, 1240.0, 64.0))
    assert len(select_crops(crops)) == 9  # the cut-off line is removed
    assert len(select_crops(crops, include_cut_off=True)) == 10
    assert {c.frame for c in select_crops(crops, clip_frame_stride=2)} == {0, 2, 9}
    # Rebuilding is idempotent; a different geometry is refused.
    assert build_crop_cache(records, tmp_path / "raw", tmp_path / "cache", config) == crops
    with pytest.raises(ValueError, match="delete it"):
        build_crop_cache(records, tmp_path / "raw", tmp_path / "cache", CropCacheConfig(pad_x=2))

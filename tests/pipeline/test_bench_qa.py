from collections.abc import Callable
from pathlib import Path

import cv2
import numpy as np

from mrz.data.manifest import write_manifest
from mrz.data.schema import ManifestRecord
from mrz.pipeline.bench import BenchmarkConfig, ablation_configs, load_test_records, result_row
from mrz.pipeline.config import PipelineConfig
from mrz.pipeline.evaluate import score
from mrz.pipeline.pipeline import MrzPipeline
from mrz.pipeline.qa import reading_grid
from mrz.utils.config import load_config
from pipeline_fakes import VALID, FakeDetector, ScriptedRecognizer, page

REPO = Path(__file__).resolve().parents[2]


def test_benchmark_yaml_validates() -> None:
    cfg = load_config(REPO / "configs/pipeline/benchmark.yaml", BenchmarkConfig)
    assert cfg.pipeline.split.params().aspect_threshold == 7.5
    assert cfg.pipeline == PipelineConfig()  # the YAML spells out the defaults


def test_ablation_configs() -> None:
    base = PipelineConfig()
    variants = ablation_configs(base)
    assert not variants["quad_only"].rotated_fallback
    paper = variants["paper"]
    assert paper.rotated_fallback and not paper.try_rotate_180 and not paper.line_count_retry
    assert variants["default"] == base and base.line_count_retry
    assert variants["default_rotate_180"].try_rotate_180


def test_test_records_filters_and_strides(
    tmp_path: Path, write_record: Callable[..., ManifestRecord]
) -> None:
    records = [write_record(tmp_path, f"img{i}", i) for i in range(5)]
    cut = records[0].model_copy(
        update={"flags": records[0].flags.model_copy(update={"any_line_cut": True})}
    )
    write_manifest([cut, *records[1:]], tmp_path / "midv500.jsonl")
    assert [r.image_id for r in load_test_records(tmp_path, "midv500")] == [
        f"img{i}" for i in range(1, 5)
    ]
    assert len(load_test_records(tmp_path, "midv500", stride=2)) == 2


def test_result_row_and_reading_grid(
    tmp_path: Path, write_record: Callable[..., ManifestRecord]
) -> None:
    record = write_record(tmp_path, "img0", 0, height=240)
    cv2.imwrite(str(tmp_path / "raw" / record.image_path), page()[:, :, ::-1])
    pipeline = MrzPipeline(FakeDetector(), ScriptedRecognizer([*VALID]), PipelineConfig(workers=1))
    grid = reading_grid(pipeline, [record], tmp_path / "raw", cols=1, cell=300)
    assert grid.shape == (300, 300, 3) and grid.dtype == np.uint8

    from mrz.pipeline.evaluate import _prediction
    from mrz.pipeline.pipeline import MrzReading

    result = score([_prediction(record, MrzReading(lines=VALID, valid=True))])
    row = result_row(result, model="x", dataset="y")
    assert row["model"] == "x" and row["full_mrz"] == 100.0 and row["valid_checks"] == 100.0

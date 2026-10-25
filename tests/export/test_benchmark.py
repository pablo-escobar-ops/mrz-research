from mrz.export.benchmark import cpu_info, measure, pipeline_latency
from mrz.pipeline.config import PipelineConfig
from mrz.pipeline.pipeline import STAGES, MrzPipeline
from pipeline_fakes import VALID, FakeDetector, ScriptedRecognizer
from pipeline_fakes import page as _page


def test_measure_counts_calls() -> None:
    calls = []
    latency = measure(lambda: calls.append(1), warmup=2, repeats=5)
    assert len(calls) == 7 and latency.n == 5
    assert 0 <= latency.min_ms <= latency.p50_ms <= latency.p90_ms


def test_pipeline_latency_reports_stages_and_work() -> None:
    recognizer = ScriptedRecognizer([*VALID] * 4)
    pipeline = MrzPipeline(FakeDetector(), recognizer, PipelineConfig(workers=1))
    latency, stages, work = pipeline_latency(pipeline, [_page(), _page()], warmup=2)
    assert latency.n == 2
    assert set(stages) == {*STAGES, "total"}
    assert work == {"ocr_lines": 2.0, "fallback_rate": 0.0}


def test_cpu_info() -> None:
    assert "logical_cpus" in cpu_info()

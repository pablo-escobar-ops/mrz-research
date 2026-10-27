import numpy as np
import pytest

from mrz.ocr.codec import CtcCodec
from mrz.ocr.wfst_decoder import RegexBiasedDecoder
from mrz.pipeline.config import PipelineConfig
from mrz.pipeline.pipeline import STAGES, MrzPipeline, StageTimes, check_lines
from pipeline_fakes import BLOCK, INVALID, VALID, FakeDetector, ScriptedRecognizer
from pipeline_fakes import page as _page


def _pipeline(texts: list[str], **overrides: object) -> tuple[MrzPipeline, ScriptedRecognizer]:
    recognizer = ScriptedRecognizer(texts)
    config = PipelineConfig.model_validate({"workers": 1, **overrides})
    return MrzPipeline(FakeDetector(), recognizer, config), recognizer


def test_check_lines() -> None:
    assert check_lines(VALID) == (True, True, 5)
    assert check_lines(INVALID)[:2] == (True, False)
    assert check_lines(["P<UTO"]) == (False, False, 0)


def test_valid_quad_reading_skips_the_fallback() -> None:
    pipeline, recognizer = _pipeline(list(VALID))
    times = StageTimes()
    reading = pipeline.read(_page(), times)
    assert reading.lines == VALID
    assert reading.candidate == "quad" and reading.valid and reading.parsed
    assert recognizer.batches == [(2, 3, 48, 1024)]
    assert times.ocr_lines == 2 and times.fallbacks == 0 and times.images == 1
    assert reading.block is not None and len(reading.line_quads) == 2
    # The fake mask lives at 256 px for a 900 px image: one mask pixel is ~3.5 source pixels.
    np.testing.assert_allclose(reading.block, BLOCK, atol=4.5)
    assert set(times.per_image_ms()) == {*STAGES, "total"}


def test_invalid_quad_reading_falls_back_to_the_rotated_box() -> None:
    pipeline, recognizer = _pipeline([*INVALID, *VALID])
    times = StageTimes()
    reading = pipeline.read(_page(), times)
    assert reading.candidate == "rotated" and reading.lines == VALID
    assert len(recognizer.batches) == 2 and times.fallbacks == 1 and times.ocr_lines == 4


def test_the_better_invalid_reading_is_kept() -> None:
    worse = (VALID[0], "L898902C36UTO7408122F1204159ZE184226B<<<<<<<")  # unparseable length
    pipeline, _ = _pipeline([*INVALID, *worse], line_count_retry=False)
    reading = pipeline.read(_page())
    assert reading.candidate == "quad" and reading.lines == INVALID and not reading.valid


TD1 = (
    "I<UTOD231458907<<<<<<<<<<<<<<<",
    "7408122F1204159UTO<<<<<<<<<<<6",
    "ERIKSSON<<ANNA<MARIA<<<<<<<<<<",
)
GARBAGE = ("P<UTOERIKSS", "L898902C36UTO")  # matches no ICAO layout


def test_unparseable_reading_retries_the_other_line_count() -> None:
    # The page's block (aspect ~14) splits into 2 lines; their reading does not parse, so the
    # same quad is read again as 3 lines, before the rotated box is tried.
    pipeline, recognizer = _pipeline([*GARBAGE, *TD1])
    times = StageTimes()
    reading = pipeline.read(_page(), times)
    assert [b[0] for b in recognizer.batches] == [2, 3]
    assert reading.lines == TD1 and reading.valid and reading.candidate == "quad"
    assert reading.line_count_retry and len(reading.line_quads) == 3
    # A second round that is a line-count retry is not a rotated-box fallback.
    assert times.line_retries == 1 and times.fallbacks == 0


def test_line_count_retry_runs_once_per_block_then_the_fallback() -> None:
    garbage3 = ("XX", "YY", "ZZ")
    pipeline, recognizer = _pipeline([*GARBAGE, *garbage3, *VALID])
    times = StageTimes()
    reading = pipeline.read(_page(), times)
    # quad (2 lines) -> quad as 3 lines -> rotated box (2 lines, valid: no retry needed)
    assert [b[0] for b in recognizer.batches] == [2, 3, 2]
    assert reading.candidate == "rotated" and reading.valid and not reading.line_count_retry
    assert times.line_retries == 1 and times.fallbacks == 1  # third round: the rotated box


def test_line_count_retry_can_be_disabled() -> None:
    pipeline, recognizer = _pipeline([*GARBAGE, *VALID], line_count_retry=False)
    reading = pipeline.read(_page())
    assert [b[0] for b in recognizer.batches] == [2, 2]
    assert reading.candidate == "rotated"


def test_fallback_can_be_disabled() -> None:
    pipeline, recognizer = _pipeline(list(INVALID), rotated_fallback=False)
    assert pipeline.read(_page()).candidate == "quad"
    assert len(recognizer.batches) == 1


def test_rotate_180_retry() -> None:
    pipeline, recognizer = _pipeline([*INVALID, *INVALID, *VALID], try_rotate_180=True)
    reading = pipeline.read(_page())
    assert reading.candidate == "quad_180" and reading.valid
    assert len(recognizer.batches) == 3


def test_batched_reading_only_retries_the_failures() -> None:
    pipeline, recognizer = _pipeline([*VALID, *INVALID, *VALID])
    times = StageTimes()
    readings = pipeline.read_many([_page(), _page()], times)
    assert [r.candidate for r in readings] == ["quad", "rotated"]
    assert [b[0] for b in recognizer.batches] == [4, 2]
    assert times.images == 2 and times.fallbacks == 1


def test_no_detection() -> None:
    recognizer = ScriptedRecognizer([])
    pipeline = MrzPipeline(FakeDetector(empty=True), recognizer, PipelineConfig(workers=1))
    reading = pipeline.read(_page())
    assert reading.failure == "empty_mask" and reading.lines == () and not recognizer.batches


def test_crop_line_height_matches_the_ocr_input() -> None:
    pipeline, _ = _pipeline([])
    assert pipeline._line_height == round(48 / 1.3)


@pytest.mark.parametrize("workers", [1, 3])
def test_threaded_and_serial_pipelines_agree(workers: int) -> None:
    pipeline, _ = _pipeline([*VALID] * 3, workers=workers)
    with pipeline:
        readings = pipeline.read_many([_page()] * 3)
    assert all(r.lines == VALID for r in readings)


class RecordingDecoder(RegexBiasedDecoder):
    """Greedy decoding that records the grammar position of every line it is asked about."""

    def __init__(self) -> None:
        super().__init__()
        self.positions: list[tuple[int, int] | None] = []

    def decode(self, probs, positions=None):  # type: ignore[no-untyped-def]
        self.positions += list(positions or [])
        return CtcCodec().decode(probs)


def test_line_decoder_gets_line_positions_and_retries_on_invalid_checks() -> None:
    decoder = RecordingDecoder()
    texts = [*INVALID, "XX", "YY", "ZZ", *VALID]
    recognizer = ScriptedRecognizer(texts)
    pipeline = MrzPipeline(FakeDetector(), recognizer, PipelineConfig(workers=1), decoder)
    reading = pipeline.read(_page())
    # quad (2 lines) parses but fails its checks -> with a biased decoder that triggers the
    # line-count retry (3 lines) before the rotated box (2 lines, valid).
    assert [b[0] for b in recognizer.batches] == [2, 3, 2]
    assert decoder.positions == [(0, 2), (1, 2), (0, 3), (1, 3), (2, 3), (0, 2), (1, 2)]
    assert reading.valid and reading.candidate == "rotated"

import http.client
import json
import threading
from collections.abc import Iterator
from pathlib import Path

import cv2
import numpy as np
import pytest
from pydantic import ValidationError

from mrz.core.formats import MrzFormat
from mrz.geometry.block import BlockCandidates
from mrz.pipeline.config import PipelineConfig
from mrz.pipeline.pipeline import MrzPipeline
from mrz.private.annotations import AnnotationStore
from mrz.private.annotator import (
    AnnotateConfig,
    Annotator,
    check_digit_positions,
    check_report,
    create_server,
)
from mrz.private.intake import IntakeConfig
from pipeline_fakes import BLOCK, INVALID, VALID, FakeDetector, ScriptedRecognizer, page

TD1 = (
    "I<UTOD231458907<<<<<<<<<<<<<<<",
    "7408122F1204159UTO<<<<<<<<<<<6",
    "ERIKSSON<<ANNA<MARIA<<<<<<<<<<",
)
QUAD = [list(map(float, p)) for p in BLOCK]


def rows(n: int = 3) -> list[dict[str, str]]:
    return [
        {
            "image_path": f"img{k}.jpg",
            "doc_id": "DOC-1" if k < 2 else f"DOC-{k}",
            "mrz_line1": VALID[0],
            "mrz_line2": VALID[1],
            "split": "train",
        }
        for k in range(n)
    ]


@pytest.fixture
def app(tmp_path: Path) -> Iterator[Annotator]:
    for k in range(3):
        cv2.imwrite(str(tmp_path / f"img{k}.jpg"), cv2.cvtColor(page(), cv2.COLOR_RGB2BGR))
    annotator = Annotator(
        rows(),
        tmp_path,
        AnnotationStore(tmp_path / "reviews.jsonl"),
        IntakeConfig(),
        PipelineConfig(workers=1),
        AnnotateConfig(port=0, open_browser=False, models=False),
        detector_min_images=2,
    )
    yield annotator
    annotator.close()


def with_models(app: Annotator, texts: list[str]) -> ScriptedRecognizer:
    recognizer = ScriptedRecognizer(texts)
    app.pipeline = MrzPipeline(FakeDetector(), recognizer, PipelineConfig(workers=1))
    app.models_state = "ready"
    return recognizer


def test_check_report_positions_and_expected_digits() -> None:
    ok = check_report(VALID)
    assert ok["valid"] and ok["format"] == "TD3" and ok["fields"]["surname"] == "ERIKSSON"
    bad = check_report(INVALID)
    failing = [c for c in bad["checks"] if not c["ok"]]
    assert failing == [{"name": "composite", "ok": False, "line": 1, "col": 43, "expected": "0"}]
    assert check_report((VALID[0], VALID[1][:-1]))["error"].startswith("no ICAO layout")
    assert check_report(("P<UTO#ERIKSSON",))["error"] == "characters outside the MRZ alphabet"


def test_check_digit_positions_point_at_the_check_digits() -> None:
    for fmt, lines in ((MrzFormat.TD3, VALID), (MrzFormat.TD1, TD1)):
        for line, col, data in check_digit_positions(fmt, lines).values():
            from mrz.core.checksum import compute_check_digit

            assert lines[line][col] == compute_check_digit(data)
    long_number = ("I<UTOD23145890<7349<<<<<<<<<<<", *TD1[1:])  # ICAO 9303-5 note j
    line, col, data = check_digit_positions(MrzFormat.TD1, long_number)["document_number"]
    assert (line, col, data) == (0, 18, "D23145890734")


def test_items_listing_and_detail(app: Annotator) -> None:
    listing = app.listing()
    assert [r["status"] for r in listing] == ["todo"] * 3
    assert listing[0]["doc_photos"] == 2 and listing[0]["label_ok"] and listing[0]["width"] == 44
    detail = app.detail(0)
    assert (detail["width"], detail["height"]) == (900, 240)
    assert detail["siblings"] == [1] and detail["label"] == list(VALID)
    with pytest.raises(KeyError):
        app.detail(3)


def test_preview_splits_the_block_like_the_pipeline(app: Annotator) -> None:
    out = app.preview(0, QUAD, 2)
    assert len(out["lines"]) == 2 and out["lines"][0]["reading"] is None
    centres = [np.mean(np.asarray(line["quad"]), axis=0)[1] for line in out["lines"]]
    assert centres[0] < centres[1]
    assert out["lines"][0]["crop"].startswith("data:image/jpeg;base64,")
    a, b = out["lines"][0]["inner"]
    assert 0 < a < b < 1
    with pytest.raises(ValueError):
        app.preview(0, QUAD, 4)


def test_preview_refuses_a_sliver_block(app: Annotator) -> None:
    # 780 x 1 px: lines 390 times wider than tall, crops past the JPEG limit of 65500 px.
    sliver = [[40.0, 60.0], [820.0, 60.0], [820.0, 61.0], [40.0, 61.0]]
    with pytest.raises(ValueError, match="too thin"):
        app.preview(0, sliver, 2)
    assert app.preview(0, QUAD, 2)["lines"]  # a real block still works


def test_preview_reads_lines_with_the_recognizer(app: Annotator) -> None:
    recognizer = with_models(app, list(VALID))
    out = app.preview(0, QUAD, 2)
    assert [line["reading"] for line in out["lines"]] == list(VALID)
    assert len(out["lines"][1]["confidences"]) == 44
    assert recognizer.batches[0][2:] == (48, 1024)


def test_suggest_keeps_the_candidate_read_closest_to_the_label(app: Annotator) -> None:
    assert app.suggest(0)["quad"] is None  # models off
    garbage = ["XXXX", "YYYY"]
    # One OCR batch: quad, quad_180, rotated, rotated_180 (2 lines each).
    with_models(app, [*garbage, *garbage, *VALID, *garbage])
    out = app.suggest(0)
    assert out["candidate"] == "rotated" and out["cer"] == 0.0
    np.testing.assert_allclose(np.asarray(out["quad"]), BLOCK, atol=5.0)
    assert app.suggest(0) is out  # cached


def test_suggest_skips_slivers_instead_of_cropping_them(app: Annotator) -> None:
    recognizer = with_models(app, [*VALID] * 4)
    sliver = np.array([[40.0, 60.0], [820.0, 60.0], [820.0, 61.5], [40.0, 61.5]])
    app.pipeline.detect = lambda images: [  # type: ignore[method-assign]
        BlockCandidates(sliver, sliver, 0, None)
    ]
    out = app.suggest(0)
    assert out["quad"] is None and "no MRZ" in out["reason"]
    assert recognizer.batches == []  # nothing was cropped or read


class ThreadSpy(ScriptedRecognizer):
    """Remembers the threads that call the recognizer."""

    def __init__(self, texts: list[str]) -> None:
        super().__init__(texts)
        self.threads: set[int] = set()

    def __call__(self, lines: np.ndarray) -> np.ndarray:
        self.threads.add(threading.get_ident())
        return super().__call__(lines)


def test_model_calls_run_on_one_long_lived_thread(app: Annotator) -> None:
    """PyTorch leaks worker threads (and memory) for every thread that calls it, and the HTTP
    server uses a new thread per request, so every model call must share one thread."""
    spy = ThreadSpy(list(VALID) * 40)
    app.pipeline = MrzPipeline(FakeDetector(), spy, PipelineConfig(workers=1))
    app.models_state = "ready"
    for _ in range(6):
        worker = threading.Thread(target=lambda: app.preview(0, QUAD, 2))  # a request thread
        worker.start()
        worker.join()
    assert len(spy.threads) == 1 and threading.get_ident() not in spy.threads


def test_save_validates_and_counts_detector_progress(app: Annotator) -> None:
    with pytest.raises(ValidationError):
        app.save(0, {"status": "done", "lines": [VALID[0], VALID[1][:-1]]})
    out = app.save(0, {"status": "done", "lines": [v.lower() for v in VALID], "mrz_quad": QUAD})
    assert out["annotation"]["lines"] == list(VALID)  # upper-cased
    assert out["summary"]["status"]["done"] == 1 and out["summary"]["detector_quads"] == 1
    app.save(1, {"status": "excluded", "reason": "unreadable"})
    assert [r["status"] for r in app.listing()] == ["done", "excluded", "todo"]
    assert app.reset(1)["summary"]["status"]["todo"] == 2


def test_config_refuses_non_loopback_hosts() -> None:
    with pytest.raises(ValidationError, match="loopback"):
        AnnotateConfig(host="0.0.0.0")


def test_http_api_needs_the_session_token_and_a_loopback_host(app: Annotator) -> None:
    server, url = create_server(app, app.config)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    port = server.server_port
    host = f"127.0.0.1:{port}"

    def call(method: str, path: str, body: object = None, headers: dict | None = None):
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
        data = None if body is None else json.dumps(body)
        hdrs = {"Host": host, **(headers or {})}
        if data is not None:
            hdrs["Content-Type"] = "application/json"
        conn.request(method, path, data, hdrs)
        res = conn.getresponse()
        payload = res.read()
        conn.close()
        return res, payload

    try:
        res, page_html = call("GET", "/")
        assert res.status == 200 and "no-store" in res.getheader("Cache-Control")
        assert "default-src 'none'" in res.getheader("Content-Security-Policy")
        token = page_html.decode().split('name="mrz-token" content="')[1].split('"')[0]
        assert len(token) > 20 and url.endswith(f":{port}/")
        assert call("GET", "/static/app.js")[0].status == 200
        assert call("GET", "/static/../annotator.py")[0].status == 404
        assert call("GET", "/api/items")[0].status == 403  # no token
        assert call("GET", "/api/items", headers={"Host": f"evil.example:{port}"})[0].status == 403
        auth = {"X-MRZ-Token": token}
        res, body = call("GET", "/api/items", headers=auth)
        assert res.status == 200 and len(json.loads(body)["items"]) == 3
        res, body = call("GET", f"/api/items/0/image?t={token}")
        assert res.status == 200 and body[:2] == b"\xff\xd8"
        res, body = call("POST", "/api/check", {"lines": list(INVALID)}, auth)
        assert json.loads(body)["valid"] is False
        res, body = call("PUT", "/api/items/0/annotation", {"status": "done", "lines": ["X"]}, auth)
        assert res.status == 400 and "ICAO" in json.loads(body)["error"]
        review = {"status": "done", "lines": list(VALID), "mrz_quad": QUAD}
        res, body = call("PUT", "/api/items/0/annotation", review, auth)
        assert res.status == 200 and app.store.get("img0.jpg") is not None
        assert call("GET", "/api/items/9", headers=auth)[0].status == 404
    finally:
        server.shutdown()
        server.server_close()

"""Review tool for the company images: ``python -m mrz.private annotate`` (on-prem, offline).

A local web app for placing the MRZ block corners on every image and checking its MRZ text
line by line. It runs on the company machine with the standard library's HTTP server, bound to
the loopback interface only, and loads nothing from the network (the page, its script and its
styles are files of this package). Reviews go to ``annotations`` (``mrz.private.annotations``);
``intake`` applies them.

The lines are found exactly as in the rest of the workflow: the block is split by the
pipeline's line splitter (``mrz.geometry.lines.split_lines``, settings from
``pipeline_config``) into the label's number of lines, and each line is cropped with the OCR
evaluation window, so the crops shown are the crops ``prepare`` will build from the corners.
With the baseline models loaded (``annotate.models``), the tool also proposes the corners (the
``aligned`` rule of ``mrz.private.localize``: the detector candidate whose reading is closest
to the label) and shows the recognizer's reading of each line next to the label.

Privacy: every response is ``Cache-Control: no-store``; the API needs a per-session token that
only the served page knows, and requests must name a loopback ``Host`` (no DNS rebinding).
Nothing is logged with an image name or MRZ text.
"""

import base64
import json
import secrets
import threading
import webbrowser
from collections import Counter, OrderedDict
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, TypeVar
from urllib.parse import parse_qs, urlsplit

import cv2
import numpy as np
import numpy.typing as npt
from pydantic import Field, ValidationError, field_validator

from mrz.core.alphabet import FILLER, is_mrz_text
from mrz.core.checksum import compute_check_digit
from mrz.core.errors import MrzError
from mrz.core.formats import MrzFormat, infer_format
from mrz.core.parse import parse_mrz
from mrz.data.imageio import image_size, read_bgr
from mrz.data.schema import QuadT
from mrz.eval.text_metrics import document_counts
from mrz.geometry.block import rotate_180
from mrz.geometry.lines import split_lines
from mrz.geometry.quads import Quad, as_quad
from mrz.geometry.rectify import quad_size, rectify
from mrz.ocr.codec import CtcCodec
from mrz.ocr.preprocess import DEFAULT_SPEC, to_input
from mrz.pipeline.config import PipelineConfig
from mrz.private.annotations import Annotation, AnnotationStore, normalize_path, row_lines, to_json
from mrz.private.intake import IntakeConfig, document_split
from mrz.utils.config import StrictModel
from mrz.utils.logging import get_logger

logger = get_logger(__name__)

LOOPBACK = ("127.0.0.1", "localhost", "::1")
STATIC = Path(__file__).with_name("annotator_ui")
STATIC_FILES = {"app.js": "text/javascript", "app.css": "text/css"}
TOKEN_PLACEHOLDER = "__MRZ_SESSION_TOKEN__"
MAX_BODY = 1 << 20
T = TypeVar("T")
# A line of any MRZ is about 20-30 times wider than tall. Beyond this a block is a degenerate
# proposal or drawing, and its line crops would be too wide to show (JPEG: 65500 px) or to hold.
MAX_LINE_ASPECT = 80.0
CAPTURES = ("photo", "scan_upright", "scan_rotated", "frame")  # the values intake accepts
CSP = (
    "default-src 'none'; script-src 'self'; style-src 'self'; img-src 'self' data:; "
    "connect-src 'self'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'"
)


class AnnotateConfig(StrictModel):
    """``configs/private/onprem.yaml``: ``annotate`` (the review tool)."""

    host: str = "127.0.0.1"  # loopback only: company images must not be served to the network
    port: int = Field(8765, ge=0, le=65535)  # 0: any free port
    open_browser: bool = True
    models: bool = True  # detector + recognizer: proposed corners, model readings
    # Detector for the proposals only (benchmark and prepare keep using ``models.detector``):
    # "baseline" (``models.detector``), "finetuned" (best run of the detector fine-tune), or a
    # checkpoint path (relative paths start at the runs folder).
    detector: str = "baseline"
    crop_line_height: int = Field(64, ge=16)  # pixels per line in the crops shown
    jpeg_quality: int = Field(90, ge=50, le=100)  # images sent to the browser
    cached_images: int = Field(6, ge=1)  # decoded images kept in memory

    @field_validator("host")
    @classmethod
    def _loopback(cls, value: str) -> str:
        if value not in LOOPBACK:
            raise ValueError(f"the review tool serves the loopback interface only {LOOPBACK}")
        return value


@dataclass(frozen=True, slots=True)
class Item:
    """One CSV row to review."""

    index: int
    image_path: str
    doc_id: str
    lines: tuple[str, ...]
    split: str
    capture: str
    quad: QuadT | None  # the CSV's mrz_quad, if any


def _csv_quad(text: str) -> QuadT | None:
    try:
        v = [float(x) for x in text.replace(",", " ").split()]
    except ValueError:
        return None
    if len(v) != 8:
        return None
    return ((v[0], v[1]), (v[2], v[3]), (v[4], v[5]), (v[6], v[7]))


def build_items(rows: Sequence[dict[str, str]], config: IntakeConfig) -> list[Item]:
    """The rows to review, in CSV order (rows without an image path and repeats left out)."""
    items: list[Item] = []
    seen: set[str] = set()
    for row in rows:
        path = normalize_path(row.get("image_path") or "")
        if not path or path in seen:
            continue
        seen.add(path)
        doc_id = (row.get("doc_id") or "").strip()
        split = (row.get("split") or "").strip().lower()
        if not split:
            split = document_split(doc_id, config) if doc_id else "unassigned"
        items.append(
            Item(
                index=len(items),
                image_path=path,
                doc_id=doc_id,
                lines=row_lines(row),
                split=split,
                capture=(row.get("capture") or "").strip() or config.default_capture,
                quad=_csv_quad(row.get("mrz_quad") or ""),
            )
        )
    return items


# --- MRZ checks -------------------------------------------------------------------------------


def check_digit_positions(fmt: MrzFormat, lines: Sequence[str]) -> dict[str, tuple[int, int, str]]:
    """``check name -> (line, column, checked data)`` of every check digit (``parse_mrz`` names)."""
    if fmt is MrzFormat.TD1:
        l1, l2 = lines[0], lines[1]
        number, number_at = l1[5:14], (0, 14)
        if l1[14] == FILLER and l1[15:30].strip(FILLER):
            extension = l1[15:30].split(FILLER, 1)[0]  # long document number (ICAO 9303-5, j)
            number, number_at = number + extension[:-1], (0, 15 + len(extension) - 1)
        return {
            "document_number": (*number_at, number),
            "birth_date": (1, 6, l2[0:6]),
            "expiry_date": (1, 14, l2[8:14]),
            "composite": (1, 29, l1[5:30] + l2[0:7] + l2[8:15] + l2[18:29]),
        }
    l2, width = lines[1], fmt.line_length
    out = {
        "document_number": (1, 9, l2[0:9]),
        "birth_date": (1, 19, l2[13:19]),
        "expiry_date": (1, 27, l2[21:27]),
    }
    if fmt is MrzFormat.TD3:
        out["personal_number"] = (1, 42, l2[28:42])
    if not fmt.is_visa:
        out["composite"] = (1, width - 1, l2[0:10] + l2[13:20] + l2[21 : width - 1])
    return out


def check_report(lines: Sequence[str]) -> dict[str, Any]:
    """Layout, check digits (with positions and expected values) and fields of MRZ lines."""
    lines = [line.strip().upper() for line in lines]
    out: dict[str, Any] = {
        "format": None,
        "error": None,
        "valid": False,
        "checks": [],
        "fields": None,
    }
    if not all(is_mrz_text(line) for line in lines):
        out["error"] = "characters outside the MRZ alphabet"
        return out
    try:
        fmt = infer_format(lines)
    except MrzError:
        out["error"] = "no ICAO layout: TD3 2x44, TD2 2x36, TD1 3x30"
        return out
    record = parse_mrz(lines)
    positions = check_digit_positions(fmt, lines)
    out["format"] = fmt.value
    out["valid"] = record.is_valid
    out["checks"] = [
        {
            "name": name,
            "ok": ok,
            "line": positions[name][0],
            "col": positions[name][1],
            "expected": compute_check_digit(positions[name][2]),
        }
        for name, ok in record.checks.items()
    ]
    out["fields"] = {
        "document_code": record.document_code,
        "issuing_state": record.issuing_state,
        "document_number": record.document_number,
        "surname": record.surname,
        "given_names": record.given_names,
        "nationality": record.nationality,
        "birth_date": record.birth_date,
        "sex": record.sex,
        "expiry_date": record.expiry_date,
    }
    return out


def _label_ok(lines: Sequence[str]) -> bool:
    try:
        return bool(lines) and parse_mrz(lines).is_valid
    except (MrzError, IndexError):
        return False


# --- the session ------------------------------------------------------------------------------


def _quad_json(quad: Quad) -> list[list[float]]:
    return [[round(float(x), 2), round(float(y), 2)] for x, y in as_quad(quad)]


def _elongated(quad: Quad | Sequence[Sequence[float]], n_lines: int) -> bool:
    """Whether the lines of the block, split into ``n_lines``, exceed ``MAX_LINE_ASPECT``."""
    width, height = quad_size(as_quad(quad))
    return height < 1.0 or width / height / n_lines > MAX_LINE_ASPECT


def _jpeg(rgb: npt.NDArray[np.uint8], quality: int) -> bytes:
    ok, data = cv2.imencode(
        ".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, quality]
    )
    if not ok:
        raise ValueError("JPEG encoding failed")
    return bytes(data.tobytes())


class Annotator:
    """Everything the review tool does, independent of HTTP.

    Args:
        rows: The company CSV rows (``mrz.private.intake.read_rows``).
        images_root: ``image_path`` is relative to this folder.
        store: Where reviews are saved.
        intake: Split settings (splits of rows without a ``split`` value).
        pipeline_config: Line splitting and OCR crop window.
        config: Tool settings.
        detector_min_images: Annotated train/val images needed to fine-tune the detector.
    """

    def __init__(
        self,
        rows: Sequence[dict[str, str]],
        images_root: Path,
        store: AnnotationStore,
        intake: IntakeConfig,
        pipeline_config: PipelineConfig,
        config: AnnotateConfig,
        detector_min_images: int = 200,
    ) -> None:
        self.items = build_items(rows, intake)
        self.images_root = images_root
        self.store = store
        self.pipeline_config = pipeline_config
        self.config = config
        self.detector_min_images = detector_min_images
        self.pipeline: Any = None  # mrz.pipeline.pipeline.MrzPipeline once loaded
        self.models_state = "off"
        self.codec = CtcCodec()
        self._label_ok = [_label_ok(item.lines) for item in self.items]
        self._docs: dict[str, list[int]] = {}
        for item in self.items:
            if item.doc_id:
                self._docs.setdefault(item.doc_id, []).append(item.index)
        self._images: OrderedDict[int, npt.NDArray[np.uint8]] = OrderedDict()
        self._jpegs: OrderedDict[int, bytes] = OrderedDict()
        self._sizes: dict[int, tuple[int, int]] = {}
        self._suggestions: dict[int, dict[str, Any]] = {}
        self._cache_lock = threading.Lock()
        # All model calls run on this one long-lived thread. The HTTP server starts a new thread
        # per request, and PyTorch's CPU backend leaves its OpenMP worker threads (~19 and ~2 MB)
        # behind for every thread that calls it: a few hundred requests exhaust the machine.
        self._infer_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="infer")

    # --- models -------------------------------------------------------------------------------

    def load_models(self, loader: Callable[[], Any]) -> threading.Thread:
        """Load the baseline pipeline in the background (the page works meanwhile)."""

        def run() -> None:
            self.models_state = "loading"
            try:
                self.pipeline = self._infer(loader)
            except (ImportError, OSError, RuntimeError, KeyError, ValueError) as exc:
                logger.warning("review tool without models: %s", type(exc).__name__)
                self.models_state = f"unavailable ({type(exc).__name__})"
                return
            self.models_state = "ready"
            logger.info("review tool: baseline models ready")

        thread = threading.Thread(target=run, name="load-models", daemon=True)
        thread.start()
        return thread

    def _infer(self, fn: Callable[[], T]) -> T:
        """Run ``fn`` on the inference thread (one at a time) and return its result."""
        return self._infer_pool.submit(fn).result()

    def close(self) -> None:
        """Release the pipeline's worker threads."""
        self._infer_pool.shutdown(wait=True)
        if self.pipeline is not None:
            self.pipeline.close()

    # --- images -------------------------------------------------------------------------------

    def item(self, index: int) -> Item:
        """The item at ``index``.

        Raises:
            KeyError: if there is none.
        """
        if not 0 <= index < len(self.items):
            raise KeyError(index)
        return self.items[index]

    def image_rgb(self, index: int) -> npt.NDArray[np.uint8]:
        """Full-resolution RGB image, EXIF orientation applied (the frame of ``mrz_quad``)."""
        with self._cache_lock:
            if index in self._images:
                self._images.move_to_end(index)
                return self._images[index]
        bgr = read_bgr(self.images_root / self.item(index).image_path)
        rgb = np.asarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), dtype=np.uint8)
        with self._cache_lock:
            self._images[index] = rgb
            while len(self._images) > self.config.cached_images:
                self._images.popitem(last=False)
        return rgb

    def image_jpeg(self, index: int) -> bytes:
        """The image as the browser shows it: decoded and re-encoded, so no EXIF rotation."""
        with self._cache_lock:
            if index in self._jpegs:
                return self._jpegs[index]
        data = _jpeg(self.image_rgb(index), self.config.jpeg_quality)
        with self._cache_lock:
            self._jpegs[index] = data
            while len(self._jpegs) > 2 * self.config.cached_images:
                self._jpegs.popitem(last=False)
        return data

    def size(self, index: int) -> tuple[int, int]:
        """``(width, height)`` of the displayed image."""
        if index not in self._sizes:
            self._sizes[index] = image_size(self.images_root / self.item(index).image_path)
        return self._sizes[index]

    # --- API ------------------------------------------------------------------------------

    def status(self, item: Item) -> str:
        """``todo``, or the status of the item's review."""
        annotation = self.store.get(item.image_path)
        return "todo" if annotation is None else annotation.status

    def summary(self) -> dict[str, Any]:
        """Progress counts, model state and the tool's settings."""
        reviews = self.store.all()
        status = Counter(self.status(item) for item in self.items)
        detector = sum(
            1
            for item in self.items
            if item.split in ("train", "val")
            and (a := reviews.get(item.image_path)) is not None
            and a.status == "done"
            and a.mrz_quad is not None
        )
        return {
            "total": len(self.items),
            "status": {k: status[k] for k in ("todo", "done", "flagged", "excluded")},
            "detector_quads": detector,
            "detector_min_images": self.detector_min_images,
            "models": self.models_state,
            "captures": list(CAPTURES),
            "annotations_file": self.store.path.name,
        }

    def listing(self) -> list[dict[str, Any]]:
        """One short row per item, for the sidebar."""
        reviews = self.store.all()
        out = []
        for item in self.items:
            review = reviews.get(item.image_path)
            lines = review.lines if review is not None and review.lines else item.lines
            out.append(
                {
                    "i": item.index,
                    "name": item.image_path,
                    "split": item.split,
                    "lines": len(lines),
                    "width": len(lines[0]) if lines else 0,
                    "status": "todo" if review is None else review.status,
                    "quad": review is not None and review.mrz_quad is not None,
                    "label_ok": self._label_ok[item.index],
                    "doc_photos": len(self._docs.get(item.doc_id, [])),
                }
            )
        return out

    def detail(self, index: int) -> dict[str, Any]:
        """Everything the page needs to review one item."""
        item = self.item(index)
        width, height = self.size(index)
        siblings = [i for i in self._docs.get(item.doc_id, []) if i != index]
        return {
            "i": index,
            "name": item.image_path,
            "width": width,
            "height": height,
            "split": item.split,
            "capture": item.capture,
            "label": list(item.lines),
            "label_ok": self._label_ok[index],
            "csv_quad": None if item.quad is None else [list(p) for p in item.quad],
            "annotation": to_json(self.store.get(item.image_path)),
            "siblings": siblings,
        }

    def _ocr_line_height(self) -> int:
        spec = self.pipeline.recognizer.spec if self.pipeline is not None else DEFAULT_SPEC
        return max(1, round(spec.height / (1 + 2 * self.pipeline_config.ocr_margin_y)))

    def preview(self, index: int, quad: Sequence[Sequence[float]], n_lines: int) -> dict[str, Any]:
        """Line quads, line crops and (with models) the recognizer's reading of each line.

        Raises:
            ValueError: for a degenerate quad or a line count other than 1-3.
        """
        if not 1 <= n_lines <= 3:
            raise ValueError("an MRZ has 1 to 3 lines")
        if _elongated(quad, n_lines):
            raise ValueError("the block is too thin for an MRZ: its lines are far too wide")
        image = self.image_rgb(index)
        cfg = self.pipeline_config
        split = split_lines(image, as_quad(quad), cfg.split.params(), n_lines)
        lines = []
        for line_quad, refined in zip(split.quads, split.refined, strict=True):
            shown = rectify(
                image, line_quad, self.config.crop_line_height, cfg.ocr_margin_x, cfg.ocr_margin_y
            )
            width = shown.image.shape[1]
            x0, _, x1, _ = shown.inner_box
            lines.append(
                {
                    "quad": _quad_json(line_quad),
                    "refined": refined,
                    "crop": "data:image/jpeg;base64,"
                    + base64.b64encode(_jpeg(shown.image, 92)).decode("ascii"),
                    "inner": [x0 / width, x1 / width],
                    "reading": None,
                    "confidences": None,
                }
            )
        pipeline = self.pipeline
        if pipeline is not None:
            height = self._ocr_line_height()
            inputs = np.stack(
                [
                    to_input(
                        rectify(image, q, height, cfg.ocr_margin_x, cfg.ocr_margin_y).image,
                        pipeline.recognizer.spec,
                    )
                    for q in split.quads
                ]
            )
            decoded = self._infer(lambda: self.codec.decode(pipeline.recognizer(inputs)))
            for line, d in zip(lines, decoded, strict=True):
                line["reading"] = d.text
                line["confidences"] = [round(float(c), 3) for c in d.confidences]
        return {"aspect": round(split.aspect, 3), "lines": lines}

    def suggest(self, index: int) -> dict[str, Any]:
        """Proposed block corners: the detector candidate read closest to the label.

        Candidates are the detector's quad and rotated box, each also read upside down (as
        ``mrz.private.localize``). Without a usable label, the reading with the most valid
        check digits wins.
        """
        if index in self._suggestions:
            return self._suggestions[index]
        pipeline = self.pipeline
        if pipeline is None:
            return {"quad": None, "reason": f"models {self.models_state}"}
        item = self.item(index)
        image = self.image_rgb(index)
        n_lines = len(item.lines) if len(item.lines) in (2, 3) else 2

        def read() -> list[Any]:
            found = pipeline.detect([image])[0]
            blocks: list[tuple[Any, Quad]] = []
            for kind, block in (("quad", found.quad), ("rotated", found.rotated)):
                if block is not None and not _elongated(block, n_lines):
                    blocks += [(kind, block), (f"{kind}_180", rotate_180(block))]
            return [
                r
                for r in (pipeline.read_blocks(image, blocks, n_lines) if blocks else [])
                if r.failure is None and r.block is not None
            ]

        readings = self._infer(read)
        if not readings:
            result: dict[str, Any] = {"quad": None, "reason": "no MRZ found by the detector"}
        else:
            if item.lines:
                scored = [
                    (document_counts(list(r.lines), list(item.lines)).cer, r) for r in readings
                ]
                cer, best = min(scored, key=lambda s: (s[0], tuple(-x for x in s[1].score()[:2])))
            else:
                best, cer = max(readings, key=lambda r: r.score()), None
            result = {
                "quad": _quad_json(best.block),
                "candidate": best.candidate,
                "cer": None if cer is None else round(cer, 4),
            }
        self._suggestions[index] = result
        return result

    def save(self, index: int, payload: dict[str, Any]) -> dict[str, Any]:
        """Validate and store a review.

        Raises:
            pydantic.ValidationError: for an invalid review (a ``ValueError``).
        """
        item = self.item(index)
        fields = {k: payload.get(k) for k in ("status", "mrz_quad", "capture", "reason")}
        fields["lines"] = tuple(str(x).strip().upper() for x in payload.get("lines") or ())
        if fields["status"] != "excluded":
            fields["reason"] = None
        annotation = Annotation.model_validate({"image_path": item.image_path, **fields})
        saved = self.store.put(annotation)
        return {"annotation": to_json(saved), "summary": self.summary()}

    def reset(self, index: int) -> dict[str, Any]:
        """Delete the review of an item."""
        self.store.remove(self.item(index).image_path)
        return {"annotation": None, "summary": self.summary()}


# --- HTTP -------------------------------------------------------------------------------------


def make_handler(app: Annotator, token: str) -> type[BaseHTTPRequestHandler]:
    """Request handler bound to a session (``app``) and its API token."""
    index_html = (
        (STATIC / "index.html").read_text(encoding="utf-8").replace(TOKEN_PLACEHOLDER, token)
    )

    class Handler(BaseHTTPRequestHandler):
        server_version = "mrz-review"
        sys_version = ""

        def log_message(self, format: str, *args: Any) -> None:
            """No per-request log lines."""

        def do_GET(self) -> None:
            self._dispatch("GET")

        def do_POST(self) -> None:
            self._dispatch("POST")

        def do_PUT(self) -> None:
            self._dispatch("PUT")

        def do_DELETE(self) -> None:
            self._dispatch("DELETE")

        # --- plumbing ---------------------------------------------------------------------

        def _send(self, status: int, body: bytes, content_type: str, **headers: str) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Referrer-Policy", "no-referrer")
            for key, value in headers.items():
                self.send_header(key.replace("_", "-"), value)
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(body)

        def _json(self, payload: Any, status: int = HTTPStatus.OK) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self._send(status, body, "application/json; charset=utf-8")

        def _error(self, status: int, message: str) -> None:
            self._json({"error": message}, status)

        def _host_ok(self) -> bool:
            host = (self.headers.get("Host") or "").strip().lower()
            port = self.server.server_port  # type: ignore[attr-defined]
            return host in {f"127.0.0.1:{port}", f"localhost:{port}", f"[::1]:{port}"}

        def _token_ok(self, query: dict[str, list[str]]) -> bool:
            given = self.headers.get("X-MRZ-Token") or (query.get("t") or [""])[0]
            return secrets.compare_digest(given, token)

        def _body(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length") or 0)
            if length > MAX_BODY:
                raise ValueError("request too large")
            if not (self.headers.get("Content-Type") or "").startswith("application/json"):
                raise ValueError("JSON body expected")
            data = json.loads(self.rfile.read(length) or b"{}")
            if not isinstance(data, dict):
                raise ValueError("JSON object expected")
            return data

        def _dispatch(self, method: str) -> None:
            if not self._host_ok():
                self._error(HTTPStatus.FORBIDDEN, "unexpected Host header")
                return
            url = urlsplit(self.path)
            parts = [p for p in url.path.split("/") if p]
            query = parse_qs(url.query)
            try:
                if method == "GET" and not parts:
                    self._send(
                        HTTPStatus.OK,
                        index_html.encode("utf-8"),
                        "text/html; charset=utf-8",
                        Content_Security_Policy=CSP,
                        X_Frame_Options="DENY",
                    )
                elif method == "GET" and len(parts) == 2 and parts[0] == "static":
                    if parts[1] not in STATIC_FILES:
                        self._error(HTTPStatus.NOT_FOUND, "not found")
                        return
                    body = (STATIC / parts[1]).read_bytes()
                    self._send(HTTPStatus.OK, body, f"{STATIC_FILES[parts[1]]}; charset=utf-8")
                elif parts and parts[0] == "api":
                    if not self._token_ok(query):
                        self._error(HTTPStatus.FORBIDDEN, "missing or wrong session token")
                        return
                    self._api(method, parts[1:])
                else:
                    self._error(HTTPStatus.NOT_FOUND, "not found")
            except (KeyError, IndexError):
                self._error(HTTPStatus.NOT_FOUND, "no such item")
            except ValidationError as exc:
                messages = [
                    str(e.get("msg", "")).removeprefix("Value error, ") for e in exc.errors()
                ]
                self._error(HTTPStatus.BAD_REQUEST, "; ".join(messages))
            except ValueError as exc:
                self._error(HTTPStatus.BAD_REQUEST, str(exc))

        def _api(self, method: str, parts: list[str]) -> None:
            route = (method, *parts[:1], *parts[2:])
            index = int(parts[1]) if len(parts) > 1 and parts[0] == "items" else -1
            if route == ("GET", "summary"):
                self._json(app.summary())
            elif route == ("GET", "items") and len(parts) == 1:
                self._json({"items": app.listing(), "summary": app.summary()})
            elif route == ("GET", "items") and len(parts) == 2:
                self._json(app.detail(index))
            elif route == ("GET", "items", "image"):
                self._send(HTTPStatus.OK, app.image_jpeg(index), "image/jpeg")
            elif route == ("POST", "items", "preview"):
                body = self._body()
                self._json(app.preview(index, body["quad"], int(body["n_lines"])))
            elif route == ("POST", "items", "suggest"):
                self._json(app.suggest(index))
            elif route == ("PUT", "items", "annotation"):
                self._json(app.save(index, self._body()))
            elif route == ("DELETE", "items", "annotation"):
                self._json(app.reset(index))
            elif route == ("POST", "check"):
                lines = self._body().get("lines") or []
                self._json(check_report([str(x) for x in lines]))
            else:
                self._error(HTTPStatus.NOT_FOUND, "not found")

    return Handler


def create_server(app: Annotator, config: AnnotateConfig) -> tuple[ThreadingHTTPServer, str]:
    """The HTTP server of a session (not started) and the URL to open."""
    token = secrets.token_urlsafe(24)
    server = ThreadingHTTPServer((config.host, config.port), make_handler(app, token))
    server.daemon_threads = True
    port = server.server_port
    host = "[::1]" if config.host == "::1" else config.host
    return server, f"http://{host}:{port}/"


def serve(app: Annotator, config: AnnotateConfig) -> None:
    """Run the review tool until Ctrl+C."""
    server, url = create_server(app, config)
    logger.info("review tool: %d images, open %s (Ctrl+C to stop)", len(app.items), url)
    if config.open_browser:
        threading.Timer(0.5, webbrowser.open, args=(url,)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        logger.info("review tool stopped; reviews are in %s", app.store.path)
    finally:
        server.server_close()
        app.close()

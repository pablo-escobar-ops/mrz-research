"""Recognition metrics: CER, PCR, line accuracy, full-MRZ accuracy (paper, Sec. II-F, Eq. 1).

Two aggregation levels are provided:

* **Corpus level** over all lines, as used for OCR-on-crops evaluation:
  ``CER = sum(lev(p, g)) / sum(|g|)`` and ``PCR = 1 - sum(min(lev(p, g), |g|)) / sum(|g|)``.
* **Per-document means**, as used for end-to-end evaluation (paper, Table IV).

A document is a sequence of MRZ lines. If the prediction has a different number of lines than
the ground truth, missing predicted lines count as empty strings and extra predicted lines count
as pure insertions (they add errors but no ground-truth characters).
"""

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import zip_longest

from rapidfuzz.distance import Levenshtein

Document = Sequence[str]


def levenshtein(pred: str, gt: str) -> int:
    """Edit distance between two strings (unit costs)."""
    return int(Levenshtein.distance(pred, gt))


@dataclass(frozen=True, slots=True)
class LineCounts:
    """Sufficient statistics for a set of lines."""

    edits: int = 0  # sum of lev(p, g)
    capped_edits: int = 0  # sum of min(lev(p, g), |g|)
    gt_chars: int = 0  # sum of |g|
    correct_lines: int = 0
    gt_lines: int = 0

    def __add__(self, other: "LineCounts") -> "LineCounts":
        return LineCounts(
            self.edits + other.edits,
            self.capped_edits + other.capped_edits,
            self.gt_chars + other.gt_chars,
            self.correct_lines + other.correct_lines,
            self.gt_lines + other.gt_lines,
        )

    @property
    def cer(self) -> float:
        """Character error rate. Can exceed 1.0 when predictions contain many insertions."""
        return self.edits / self.gt_chars if self.gt_chars else 0.0

    @property
    def pcr(self) -> float:
        """Per-character recognition rate, in [0, 1]."""
        return 1.0 - self.capped_edits / self.gt_chars if self.gt_chars else 1.0

    @property
    def line_accuracy(self) -> float:
        """Share of ground-truth lines recognized exactly."""
        return self.correct_lines / self.gt_lines if self.gt_lines else 1.0


def line_counts(pred: str, gt: str) -> LineCounts:
    """Statistics for a single (prediction, ground truth) line pair."""
    dist = levenshtein(pred, gt)
    return LineCounts(
        edits=dist,
        capped_edits=min(dist, len(gt)),
        gt_chars=len(gt),
        correct_lines=int(pred == gt),
        gt_lines=1,
    )


def document_counts(pred: Document, gt: Document) -> LineCounts:
    """Statistics for one document (see module docstring for line-count mismatches)."""
    total = LineCounts()
    for p, g in zip_longest(pred, gt):
        if g is None:  # extra predicted line: insertions only
            total = total + LineCounts(edits=len(p), capped_edits=0)
        else:
            total = total + line_counts(p or "", g)
    return total


def is_exact_document(pred: Document, gt: Document) -> bool:
    """True if the full MRZ is recognized perfectly (same lines, same count)."""
    return list(pred) == list(gt)


@dataclass(frozen=True, slots=True)
class TextMetrics:
    """Aggregate recognition metrics. All rates are fractions in [0, 1] (CER may exceed 1)."""

    n_documents: int
    n_lines: int
    full_mrz_accuracy: float
    line_accuracy: float
    cer: float
    pcr: float
    mean_document_line_accuracy: float
    mean_document_cer: float


def summarize(pred_docs: Sequence[Document], gt_docs: Sequence[Document]) -> TextMetrics:
    """Compute corpus-level and per-document-mean metrics.

    Raises:
        ValueError: if the number of predicted and ground-truth documents differs.
    """
    if len(pred_docs) != len(gt_docs):
        raise ValueError(f"{len(pred_docs)} predictions vs {len(gt_docs)} ground truths")
    if not gt_docs:
        raise ValueError("cannot summarize an empty evaluation set")

    per_doc = [document_counts(p, g) for p, g in zip(pred_docs, gt_docs, strict=True)]
    corpus = sum(per_doc, LineCounts())
    n = len(gt_docs)
    exact = sum(is_exact_document(p, g) for p, g in zip(pred_docs, gt_docs, strict=True))
    return TextMetrics(
        n_documents=n,
        n_lines=corpus.gt_lines,
        full_mrz_accuracy=exact / n,
        line_accuracy=corpus.line_accuracy,
        cer=corpus.cer,
        pcr=corpus.pcr,
        mean_document_line_accuracy=sum(c.line_accuracy for c in per_doc) / n,
        mean_document_cer=sum(c.cer for c in per_doc) / n,
    )


def per_document_cer(pred_docs: Sequence[Document], gt_docs: Sequence[Document]) -> list[float]:
    """Per-document CER values, e.g. as paired samples for a Wilcoxon test."""
    return [document_counts(p, g).cer for p, g in zip(pred_docs, gt_docs, strict=True)]


def confusion_pairs(
    preds: Sequence[str], gts: Sequence[str], max_distance: int = 2
) -> Counter[tuple[str, str]]:
    """Count (ground truth char, predicted char) substitutions on near-miss lines.

    Only lines with ``0 < lev <= max_distance`` are considered, matching the paper's error
    analysis of near-perfect failures (Sec. III-B).
    """
    counts: Counter[tuple[str, str]] = Counter()
    for pred, gt in zip(preds, gts, strict=True):
        if not 0 < levenshtein(pred, gt) <= max_distance:
            continue
        for op in Levenshtein.editops(gt, pred):
            if op.tag == "replace":
                counts[(gt[op.src_pos], pred[op.dest_pos])] += 1
    return counts

import csv
import json
import math
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import pytest

from mrz.private.cli import Layout, ModelsConfig, OnPremConfig, _run_name, step_export
from mrz.private.intake import (
    IntakeConfig,
    document_split,
    intake,
    read_samples,
    summarize,
    write_samples,
)
from mrz.private.report import (
    PrivacyLeakError,
    assert_no_leaks,
    scan_for_leaks,
    secrets_from_csv,
    write_json,
)

TD3 = (
    "P<UTOERIKSSON<<ANNA<MARIA<<<<<<<<<<<<<<<<<<<",
    "L898902C36UTO7408122F1204159ZE184226B<<<<<10",
)
TD1 = (
    "I<UTOD231458907<<<<<<<<<<<<<<<",
    "7408122F1204159UTO<<<<<<<<<<<6",
    "ERIKSSON<<ANNA<MARIA<<<<<<<<<<",
)
HEADER = ["image_path", "doc_id", "mrz_line1", "mrz_line2", "mrz_line3", "capture", "mrz_quad"]


def make_dataset(tmp_path: Path, n_docs: int = 20, per_doc: int = 3) -> tuple[Path, Path]:
    images = tmp_path / "images"
    images.mkdir()
    rows = []
    for d in range(n_docs):
        lines = TD1 if d % 5 == 0 else TD3
        for k in range(per_doc):
            name = f"holder_{d:03d}_{k}.jpg"
            cv2.imwrite(str(images / name), np.full((60, 80, 3), 200, np.uint8))
            quad = "1 1 70 1 70 20 1 20" if k == 0 else ""
            rows.append(
                [name, f"PASSPORT-{d:04d}", *lines, *([""] * (3 - len(lines))), "photo", quad]
            )
    rows.append(["missing.jpg", "PASSPORT-9999", *TD3, "", "photo", ""])  # file not found
    rows.append(
        ["holder_000_0.jpg", "PASSPORT-0000", "P<UTO", "XYZ", "", "photo", ""]
    )  # bad layout
    rows.append(["holder_001_0.jpg", "PASSPORT-0001", *TD3, "", "photo", ""])  # duplicate path
    rows.append(["holder_002_0.jpg", "PASSPORT-0002", *TD3, "", "selfie", ""])  # bad capture
    rows.append(["holder_003_0.jpg", "PASSPORT-0003", *TD3, "", "photo", "1 2 3"])  # bad quad
    csv_path = tmp_path / "dataset.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(HEADER)
        writer.writerows(rows)
    return csv_path, images


def test_intake_validates_splits_by_document_and_takes_a_subset(tmp_path: Path) -> None:
    csv_path, images = make_dataset(tmp_path)
    result = intake(csv_path, images, IntakeConfig(finetune_subset=0.5))
    report = result.report
    assert report["rows"] == 65 and report["usable_images"] == 60
    assert report["excluded_rows"] == {
        "image file not found": 1,
        "line count/length matches no ICAO layout": 1,
        "duplicate image_path": 1,
        "unknown capture value": 1,
        "malformed mrz_quad": 1,
    }
    assert report["images_by_format"] == {"TD3": 48, "TD1": 12}
    assert report["with_mrz_quad"] == 20 and report["check_digits_valid_share"] == 1.0
    # 20 documents, each split by its own hash (document_split); half the training documents
    # (rounded up) form the fine-tuning subset, the rest is unassigned.
    split = Counter(document_split(f"PASSPORT-{d:04d}", IntakeConfig()) for d in range(20))
    subset = math.ceil(split["train"] / 2)
    assert report["documents_by_split"] == {
        "train": subset,
        "unassigned": split["train"] - subset,
        "val": split["val"],
        "test": split["test"],
    }
    splits: dict[str, set[str]] = {}
    for s in result.samples:
        splits.setdefault(s.doc_key, set()).add(s.split)
    assert all(len(v) == 1 for v in splits.values())  # no document in two splits
    # Identifiers are hashed: no company id or file name in the samples' ids.
    assert all("PASSPORT" not in s.doc_key and "holder" not in s.sample_id for s in result.samples)
    write_samples(result.samples, tmp_path / "s.jsonl")
    assert read_samples(tmp_path / "s.jsonl") == result.samples


def test_subset_is_nested_and_test_split_is_stable(tmp_path: Path) -> None:
    csv_path, images = make_dataset(tmp_path)
    small = intake(csv_path, images, IntakeConfig(finetune_subset=0.25)).samples
    large = intake(csv_path, images, IntakeConfig(finetune_subset=0.75)).samples
    train = lambda xs: {s.doc_key for s in xs if s.split == "train"}  # noqa: E731
    test = lambda xs: {s.doc_key for s in xs if s.split == "test"}  # noqa: E731
    assert train(small) < train(large)  # a larger subset contains the smaller one
    assert test(small) == test(large)  # subsets never change the test documents


def test_bad_fractions_and_missing_columns(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        IntakeConfig(train_fraction=0.9, val_fraction=0.1)
    bad = tmp_path / "bad.csv"
    bad.write_text("image_path,doc_id\nx.jpg,1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="mrz_line1"):
        intake(bad, tmp_path, IntakeConfig())
    (tmp_path / "tiny").mkdir()
    csv_path, images = make_dataset(tmp_path / "tiny", n_docs=2)  # 70/15/15 of 2: val empty
    with pytest.raises(ValueError, match="too few documents"):
        intake(csv_path, images, IntakeConfig())


def test_runs_are_named_by_data_selection() -> None:
    def name(**intake_cfg: float) -> str:
        cfg = OnPremConfig(
            dataset_csv=Path("d.csv"),
            images_root=Path("i"),
            models=ModelsConfig(ocr=Path("o.pt"), detector=Path("d.pt")),
            intake=IntakeConfig(**intake_cfg),
        )
        return _run_name("ft", cfg)

    assert len({name(), name(finetune_subset=0.5), name(subset_seed=1), name(split_seed=1)}) == 4
    # resolve_checkpoint takes a name with a suffix for a file path
    assert name(finetune_subset=0.25) == "ft_subset0p25_seeds0-0"


def test_export_is_skipped_without_onnx(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import importlib.util

    real = importlib.util.find_spec
    monkeypatch.setattr(
        importlib.util, "find_spec", lambda name, *a: None if name == "onnx" else real(name, *a)
    )
    cfg = OnPremConfig(
        dataset_csv=tmp_path / "missing.csv",
        images_root=tmp_path,
        workdir=tmp_path / "work",
        models=ModelsConfig(ocr=Path("o.pt"), detector=Path("d.pt")),
    )
    lay = Layout(cfg.workdir)
    step_export(cfg, lay)  # does not need the models when it skips
    report = json.loads((lay.report / "export.json").read_text(encoding="utf-8"))
    assert report == {"skipped": "not installed: onnx"}


def test_summary_and_reports_carry_no_identifying_content(tmp_path: Path) -> None:
    csv_path, images = make_dataset(tmp_path)
    result = intake(csv_path, images, IntakeConfig())
    report_dir = tmp_path / "report"
    write_json(report_dir, "intake", summarize(result.samples, 65))
    assert assert_no_leaks(report_dir, csv_path) == 1


@pytest.mark.parametrize(
    "leak",
    [TD3[1], "ERIKSSON", "L898902C3", "PASSPORT-0007", "holder_004_1", TD1[0].lower()],
)
def test_leak_scan_catches_lines_numbers_names_ids_and_file_names(
    tmp_path: Path, leak: str
) -> None:
    csv_path, _ = make_dataset(tmp_path)
    report_dir = tmp_path / "report"
    write_json(report_dir, "ok", {"line_accuracy": 0.9})
    (report_dir / "bad.json").write_text(json.dumps({"example": f"x {leak} y"}), encoding="utf-8")
    hits = scan_for_leaks(report_dir, secrets_from_csv(csv_path))
    assert {name for name, _ in hits} == {"bad.json"}
    with pytest.raises(PrivacyLeakError) as err:
        assert_no_leaks(report_dir, csv_path)
    assert leak.upper() not in str(err.value).upper()  # the error never repeats the secret


def test_numeric_secrets_match_whole_numbers_only(tmp_path: Path) -> None:
    (tmp_path / "metrics.json").write_text('{"acc": 0.9615384, "n": 9615}', encoding="utf-8")
    assert scan_for_leaks(tmp_path, {"9615", "961538"}) == []  # too short / inside a number
    (tmp_path / "ids.txt").write_text("doc 961538\n", encoding="utf-8")
    assert [name for name, _ in scan_for_leaks(tmp_path, {"961538"})] == ["ids.txt"]


def test_names_match_whole_words_and_hits_say_what_and_where(tmp_path: Path) -> None:
    # Real names inside ordinary report words: "labels", "labelled", "bucket", "train".
    names = {"ABEL": "a name", "BELL": "a name", "BUCK": "a name", "RAIN": "a name"}
    (tmp_path / "collect.json").write_text(
        json.dumps(
            {
                "labels": 3,
                "labelled": 3,
                "failed": {"not found in the bucket": 1},
                "split": {"train": 2},
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    assert scan_for_leaks(tmp_path, names) == []
    # The same names as words, or between MRZ fillers, are found, with kind and line.
    (tmp_path / "leak.md").write_text("ok\nholder: ABEL\nP<UTOBUCK<<X\n", encoding="utf-8")
    assert scan_for_leaks(tmp_path, names) == [("leak.md", "a name on line 2")]
    # A document number followed by its check digit is still found.
    (tmp_path / "leak.md").write_text("doc L898902C36\n", encoding="utf-8")
    assert scan_for_leaks(tmp_path, {"L898902C3": "a document number"}) == [
        ("leak.md", "a document number on line 1")
    ]

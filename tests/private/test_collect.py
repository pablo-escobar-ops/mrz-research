import csv
import io
import json
from collections import Counter
from datetime import date
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest

from mrz.private import collect
from mrz.private.intake import IntakeConfig, document_split, intake

TD3 = (
    "P<UTOERIKSSON<<ANNA<MARIA<<<<<<<<<<<<<<<<<<<",
    "L898902C36UTO7408122F1204159ZE184226B<<<<<10",
)
OTHER = (TD3[0], "X123456784UTO8001014M3001015<<<<<<<<<<<<<<02")  # another passport
JPEG = cv2.imencode(".jpg", np.full((40, 60, 3), 200, np.uint8))[1].tobytes()


class FakeClientError(Exception):
    def __init__(self, code: str) -> None:
        super().__init__(code)
        self.response = {"Error": {"Code": code}}


class FakeS3:
    """The parts of a boto3 S3 client that mrz.private.collect uses."""

    def __init__(self, objects: dict[tuple[str, str], bytes]) -> None:
        self.objects = objects
        self.fetched: Counter[str] = Counter()

    def get_paginator(self, name: str) -> "FakeS3":
        assert name == "list_objects_v2"
        return self

    def paginate(self, Bucket: str, Prefix: str, Delimiter: str | None = None) -> Any:  # noqa: N803
        keys = sorted(k for b, k in self.objects if b == Bucket and k.startswith(Prefix))
        if Delimiter:
            rest = [k[len(Prefix) :] for k in keys]
            common = sorted({Prefix + r.split("/")[0] + "/" for r in rest if "/" in r})
            yield {"CommonPrefixes": [{"Prefix": c} for c in common]}
        else:
            yield {"Contents": [{"Key": k, "Size": len(self.objects[(Bucket, k)])} for k in keys]}

    def download_file(self, bucket: str, key: str, filename: str) -> None:
        self.fetched[key] += 1
        Path(filename).write_bytes(self.objects[(bucket, key)])

    def get_object(self, Bucket: str, Key: str) -> dict[str, Any]:  # noqa: N803
        self.fetched[Key] += 1
        if (Bucket, Key) not in self.objects:
            raise FakeClientError("NoSuchKey")
        return {"Body": io.BytesIO(self.objects[(Bucket, Key)])}


def _record(image_id: str, lines: tuple[str, ...]) -> dict[str, Any]:
    return {"id": "x", "fields": {"image_id": image_id, "mrz_text": "".join(lines)}}


def test_mrz_lines_cuts_a_single_string_into_icao_lines() -> None:
    assert collect.mrz_lines("".join(TD3)) == TD3
    assert collect.mrz_lines("".join(TD3).lower() + "\n") == TD3
    assert collect.mrz_lines(TD3[0] + "\r\n" + TD3[1]) == TD3
    spaced = "".join(TD3).replace("<", " ")  # a label typed with spaces for fillers
    assert collect.mrz_lines(spaced) == TD3
    with pytest.raises(ValueError, match="length matches no ICAO layout"):
        collect.mrz_lines(TD3[0])
    with pytest.raises(ValueError, match="outside the MRZ alphabet"):
        collect.mrz_lines("".join(TD3).replace("P<", "P-"))


def test_document_id_groups_photos_of_one_passport() -> None:
    assert collect.document_id(TD3, "a") == collect.document_id(TD3, "b")
    assert collect.document_id(TD3, "a")[0] == "UTO-L898902C3-740812"
    assert collect.document_id(OTHER, "a")[0] != collect.document_id(TD3, "a")[0]
    blank = (TD3[0], "<" * 44)
    assert collect.document_id(blank, "img7") == ("image:img7", False)


def test_collect_end_to_end_then_intake(tmp_path: Path) -> None:
    prefix = "extractions/staging/"
    day1 = [_record("img1", TD3), _record("img2", TD3), {"fields": {"image_id": "img9"}}]
    s3 = FakeS3(
        {
            ("analytics", f"{prefix}d=2026-10-01/a.json"): json.dumps(day1).encode(),
            ("analytics", f"{prefix}d=2026-10-02/b.json"): (
                json.dumps(_record("img3", OTHER)) + "\n" + json.dumps(_record("img4", OTHER))
            ).encode(),  # JSON Lines
            ("analytics", f"{prefix}d=2026-10-02/c.json"): json.dumps(
                _record("img1", TD3)  # labelled again on a later day
            ).encode(),
            ("analytics", f"{prefix}d=2026-10-02/notes.txt"): b"ignored",
            ("images", "img1"): JPEG,
            ("images", "img2"): JPEG,
            ("images", "img3"): b"not an image",
            # img4 missing from the bucket
        }
    )
    source = collect.LabelSource(bucket="analytics", prefix=prefix)
    labels_dir, images_root = tmp_path / "labels", tmp_path / "images"
    assert collect.list_days(s3, source) == ["2026-10-01", "2026-10-02"]
    later = collect.LabelSource(bucket="analytics", prefix=prefix, days_from=date(2026, 10, 2))
    assert collect.list_days(s3, later) == ["2026-10-02"]
    report = collect.download_labels(s3, source, labels_dir)
    assert report["files"] == 3 and report["downloaded"] == 3
    assert collect.download_labels(s3, source, labels_dir)["downloaded"] == 0  # resumed

    labels, parsing = collect.parse_labels(collect.label_files(labels_dir))
    assert {lb.image_id for lb in labels} == {"img1", "img2", "img3", "img4"}
    assert next(lb for lb in labels if lb.image_id == "img1").day == "2026-10-02"
    assert parsing["records"] == 6 and parsing["documents"] == 2
    assert parsing["problems"] == {
        "record without fields.image_id or fields.mrz_text": 1,
        "image labelled more than once: latest label kept": 1,
    }

    images = collect.ImageSource(bucket="images")
    paths, outcome = collect.download_images(s3, images, labels, images_root, workers=2)
    assert paths == {"img1": "img1.jpg", "img2": "img2.jpg"}
    assert outcome["failed"] == {
        "not a supported image format": 1,
        "image not found in the bucket": 1,
    }
    before = s3.fetched["img1"]
    collect.download_images(s3, images, labels, images_root, workers=2)
    assert s3.fetched["img1"] == before  # already on disk: not fetched again

    config = IntakeConfig()
    csv_path = tmp_path / "dataset.csv"
    written = collect.write_dataset_csv(labels, paths, csv_path, config)
    assert written["rows"] == 2 and written["labels_without_image"] == 2
    with csv_path.open(encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert [r["mrz_line1"] for r in rows] == [TD3[0], TD3[0]]
    assert rows[0]["mrz_line3"] == "" and rows[0]["doc_id"] == rows[1]["doc_id"]
    assert {r["split"] for r in rows} == {document_split(rows[0]["doc_id"], config)}

    # Intake honours the written split (one document here, so it is the only split used).
    with pytest.raises(ValueError, match="too few documents"):
        intake(csv_path, images_root, config)


def test_document_split_is_stable_when_data_grows() -> None:
    config = IntakeConfig()
    docs = [f"UTO-{i:06d}-800101" for i in range(3000)]
    before = {d: document_split(d, config) for d in docs[:1000]}
    after = {d: document_split(d, config) for d in docs}  # more days, more documents
    assert all(after[d] == s for d, s in before.items())
    shares = Counter(after.values())
    assert abs(shares["train"] / 3000 - 0.70) < 0.03
    assert abs(shares["test"] / 3000 - 0.15) < 0.03
    assert document_split(docs[0], IntakeConfig(split_seed=1)) in ("train", "val", "test")


def test_intake_split_column_is_checked(tmp_path: Path) -> None:
    images = tmp_path / "images"
    images.mkdir()
    rows = []
    for i, split in enumerate(["train", "train", "val", "test", "bogus"]):
        (images / f"{i}.jpg").write_bytes(JPEG)
        rows.append([f"{i}.jpg", f"DOC{i}", *TD3, "", split])
    path = tmp_path / "dataset.csv"

    def write(table: list[list[str]]) -> None:
        with path.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            writer.writerow(
                ["image_path", "doc_id", "mrz_line1", "mrz_line2", "mrz_line3", "split"]
            )
            writer.writerows(table)

    write(rows)
    result = intake(path, images, IntakeConfig())
    assert result.report["excluded_rows"] == {"unknown split value": 1}
    assert result.report["documents_by_split"] == {"train": 2, "val": 1, "test": 1}
    (images / "5.jpg").write_bytes(JPEG)
    write([*rows[:4], ["5.jpg", "DOC0", *TD3, "", "test"]])  # DOC0 again, in another split
    with pytest.raises(ValueError, match="several splits"):
        intake(path, images, IntakeConfig())

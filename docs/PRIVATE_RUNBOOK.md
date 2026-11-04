# On-prem runbook: fine-tune and benchmark on proprietary data

This bundle fine-tunes the MRZ reader on the company's own documents and measures **baseline
vs fine-tuned** on held-out documents. It runs entirely on the company machine.

> **Privacy rules (non-negotiable).** Company images and MRZ text never leave the machine.
> Everything containing them is written under `work/onprem_only/`. Only `work/report/` may be
> copied off the machine: it holds aggregate numbers only, and every step re-scans it for
> MRZ lines, document numbers, names, document ids and file names from the company CSV
> (`python -m mrz.private scan`). Never copy `work/onprem_only/`, the CSV or the images.

## 0. What is in the bundle

| Path | What |
|---|---|
| `src/`, `configs/`, `docs/`, `tests/` | the code at commit `BUNDLE_MANIFEST.json → git.sha` |
| `models/ocr_baseline.pt` | SVTRv2-T recognizer trained on public data (MIDV-2020) |
| `models/detector_baseline.pt` | MobileNetV3 U-Net MRZ detector trained on public data |
| `fonts/` | OCR-B (only if present; needed only for synthetic training batches) |
| `templates/private_dataset_template.csv` | the data format, with a fictitious ICAO specimen row |
| `configs/private/onprem.yaml` | all settings of this workflow |
| `verify_bundle.py`, `BUNDLE_MANIFEST.json` | integrity check (sha256 of every file) |

## 1. Machine requirements

- Python 3.10–3.13, 64-bit. Linux or Windows.
- An NVIDIA GPU with ≥ 8 GB is strongly recommended (CUDA build of PyTorch). On CPU,
  fine-tuning works but takes roughly 20–50× longer; start with a small subset.
- Disk: about 3× the size of the company images, plus 2 GB.
- RAM: 16 GB.

## 2. Unpack, verify, install

```bash
unzip mrz_onprem_<sha>.zip && cd mrz_onprem_<sha>
python verify_bundle.py                    # must print "0 problems" (standard library only)
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
```

**With a package index** (PyPI, or the company's Artifactory / Nexus mirror):

```bash
python -m pip install --upgrade pip
# PyTorch first, matching the machine's CUDA (https://pytorch.org/get-started/locally/), e.g.:
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
pip install --prefer-binary -e ".[train,export,notebook,storage]"   # Jupyter + figures, S3
```

`--prefer-binary` matters on internal mirrors: when the newest version of a package exists
there only as source (`.tar.gz`), pip would otherwise try to compile it (onnx needs CMake and
a C++ compiler) and fail; with it, pip takes the newest version that has a wheel.

**Offline**: build a wheelhouse on a machine with internet access **and the same OS, Python
version and CPU architecture**, copy it over, then install from it:

```bash
# on the connected machine, from the bundle root:
pip download -d wheelhouse torch torchvision --index-url https://download.pytorch.org/whl/cu124
pip download --prefer-binary -d wheelhouse ".[train,export,notebook,storage]"
# on the company machine:
pip install --no-index --find-links wheelhouse torch torchvision
pip install --no-index --find-links wheelhouse -e ".[train,export,notebook,storage]"
```

Then check the environment (writes `work/report/env.json`):

```bash
python -m mrz.private verify      # same integrity check, from Python
python -m mrz.private env
```

## 3. Prepare the company data

### 3a. From StorageGRID and MinIO (automatic)

Notebook 09, section 2 (or `python -m mrz.private collect`) builds `private_data/` from the
company servers. Install the `storage` extra as well (`pip install -e ".[storage]"`, boto3).

1. Every label JSON file under `s3://analytics/extractions/staging/d=YYYY-MM-DD/` (all days,
   or `collect.labels.days_from` / `days_to`) is mirrored to `private_data/labels/`. Re-runs
   only fetch new files.
2. Each record's `fields.image_id` (MinIO object id) and `fields.mrz_text` (the whole MRZ in
   one string) are parsed. A passport MRZ (88 characters) is cut into its two 44-character
   lines. The physical document is identified from the MRZ (issuing state + document number +
   birth date), so several photos of one passport stay in one split.
3. The images are downloaded from MinIO (`collect.images.bucket`, object key
   `collect.images.key_template`, default `{image_id}`) to `private_data/images/`, in
   parallel; images already on disk are skipped.
4. `private_data/dataset.csv` is written with a `split` column: train / val / test per
   document (70/15/15, from `intake`), from a seeded hash of the document identity. It never
   changes when days are added, so a test passport can never move into training.

Settings: `collect` in `configs/private/onprem.yaml`, or the notebook's `COLLECT` cell
(endpoints, CA bundle, buckets, key template, date range, workers). Credentials are never
stored: the notebook reads `MRZ_STORAGEGRID_ACCESS_KEY` / `MRZ_STORAGEGRID_SECRET_KEY` and
`MRZ_MINIO_ACCESS_KEY` / `MRZ_MINIO_SECRET_KEY`, or asks for them (hidden input); the command
line needs the four variables. Excluded records and failed downloads are counted by reason in
`work/report/collect.json`.

### 3b. By hand

Put the images under `private_data/images/` and write `private_data/dataset.csv` in the
format of `templates/private_dataset_template.csv` (UTF-8, header row, one row per image):

| column | required | content |
|---|---|---|
| `image_path` | yes | path of the image, relative to `private_data/images/` |
| `doc_id` | yes | identity of the **physical document**: all photos of the same passport/ID card share it. Used to split train/val/test by document, so no document is both trained and tested on |
| `mrz_line1`, `mrz_line2` | yes | the ground-truth MRZ lines exactly as printed, `<` as filler (TD3: 2×44, TD2: 2×36) |
| `mrz_line3` | ID cards | third line of TD1 cards (3×30) |
| `capture` | no | `photo` (default), `scan_upright`, `scan_rotated`, `frame` |
| `mrz_quad` | no | MRZ block corners `x1 y1 x2 y2 x3 y3 x4 y4`: top-left, top-right, bottom-right, bottom-left of the text block in pixels (as the image is displayed). Needed only to fine-tune the detector (≥ 200 annotated training images) |
| `split` | no | `train` / `val` / `test`, the same for every image of a document. Empty: decided per document from a seeded hash of `doc_id` (stable as data is added) |

Notes:
- The MRZ text usually comes from the document database; it must be the **true** MRZ, not an
  OCR result.
- Images whose MRZ is cut off or unreadable may stay in: the benchmark measures them too.
- Rows with problems are skipped and **counted** in `work/report/intake.json` (by reason,
  never by content). Fix and re-run until the counts look right.
- Paths are configurable in `configs/private/onprem.yaml` (`dataset_csv`, `images_root`).

### 3c. Review the images (optional, recommended)

The label server gives the MRZ *text*; it does not say where the lines are, and it is
sometimes wrong. The review tool shows every image of the CSV in the browser, on this machine
only, so you can place the MRZ corners and check the text line by line:

```bash
python -m mrz.private annotate             # opens http://127.0.0.1:8765/ ; Ctrl+C to stop
```

- It loads nothing from the network and serves the loopback interface only (`annotate.host`
  cannot be anything else). Reviews are saved on every confirmation to
  `private_data/annotations.jsonl` (`annotations` in the config): on-prem data, never transfer
  it. The CSV is never edited; `intake` applies the reviews (`report/intake.json → review`
  counts them), so re-running `collect` keeps them.
- With the baseline models (`annotate.models: true`, the default) the corners are proposed for
  you (the detector candidate read closest to the label, as in `prepare`) and every line shows
  the model's reading under the label, character by character, with differences highlighted.
  Without PyTorch the tool still works; you draw the corners yourself.
- After a detector fine-tune, `annotate.detector: finetuned` (or a checkpoint path) gives better
  proposals for the remaining images. It affects the review tool only: `prepare` and the
  benchmark's baseline keep using `models.detector`. Proposals pull reviewers towards the
  model's own corners, so label the **test** split without them (`annotate.models: false`, or
  draw the corners with `D`) if you want its detector numbers to stay honest.
- The line crops are cut exactly as `prepare` will cut them from your corners (same line
  splitter, same OCR window), and each text field is spaced to the characters of its crop.
- For each image: check the corners (the thick edge with the arrow is the top of the first
  line, in reading direction; `R` turns it), compare the text with the crop, fix it, then
  `↵` (Save & Next). `F` flags an image for later; `X` excludes it (no MRZ, unreadable, label
  of another document). Excluded images are left out of every split. Press `?` for all
  keyboard shortcuts.
- The sidebar shows how many train/val images have corners: the detector is fine-tuned once
  `detector_finetune_min_images` (200) are reached. Corners on test images make the crop-level
  benchmark cover hard images too.
- Correcting a document number or birth date changes the document identity that `collect`
  derived from the MRZ; intake then gives the image the corrected document's id and split.
  Review all photos of a document alike (the inspector lists them), or one photo of a
  passport may end up in another split than its siblings.

## 4. Choose the settings

In `configs/private/onprem.yaml`:
- `intake.finetune_subset`: share of the **training documents** used for fine-tuning
  (1.0 = all; 0.25 = a quarter, chosen at random by document with `subset_seed`). The test
  documents are the same whatever the subset, so runs with different subsets are comparable.
- `intake.train_fraction` / `val_fraction`: 0.70 / 0.15 (test 0.15), as the reference paper.
- `ocr_finetune_overrides`: e.g. `{max_steps: 1500, batch_size: 32}` for a small GPU.

## 5. Run

**Recommended: the notebook.** From the bundle root:

```bash
jupyter lab notebooks/09_onprem_finetune.ipynb
```

It runs the steps below one section at a time, explains each, and shows figures after
every step: the data and its splits, how the MRZ lines were located, the fine-tuning curves,
and the baseline vs fine-tuned benchmark (accuracy and CER with 95% intervals, a
significance verdict, failure modes, latency, and accuracy by MRZ format, capture and field).
The aggregate figures are also saved to `work/report/figures/`. Settings can be overridden in
its first code cell. Clear its outputs before copying the notebook anywhere.

**Or the command line**, each step on its own or everything at once (same steps, same
reports, no figures):

```bash
python -m mrz.private all                  # = the steps below in order
```

| Step | Command | Time (GPU, ~5k images) | Output |
|---|---|---|---|
| environment | `python -m mrz.private env` | seconds | `report/env.json` |
| intake | `python -m mrz.private intake` | 1 min | `report/intake.json` |
| localize + caches | `python -m mrz.private prepare` | 10–30 min | `report/prepare.json` |
| fine-tune recognizer | `python -m mrz.private finetune-ocr` | 1–3 h (resumable) | `report/finetune_ocr.json` |
| fine-tune detector | `python -m mrz.private finetune-det` | 1–2 h, only with `mrz_quad` | `report/finetune_det.json` |
| benchmark | `python -m mrz.private benchmark` | 20–60 min | `report/benchmark.json`, `report/benchmark.md` |
| ONNX export | `python -m mrz.private export` | minutes | `report/export.json`, models in `onprem_only/onnx/` |

Interrupted fine-tuning resumes from its last checkpoint when the step is run again.

What happens:
- **prepare** finds the MRZ lines in each image. With `mrz_quad` it uses the given corners.
  Otherwise the baseline detector proposes candidates; each is read by the baseline recognizer,
  and the candidate closest to the known text is kept if its error rate is ≤ 25%
  (`localize.max_align_cer`). `report/prepare.json` lists how many images were localized each
  way per split. Images that cannot be localized still count in the end-to-end benchmark.
- **benchmark** compares, on the **test documents** only:
  1. recognizer accuracy on the MRZ line crops: baseline vs fine-tuned, with plain and
     regex-biased decoding;
  2. the whole pipeline on the full images: baseline vs fine-tuned (+ regex-biased).
  Each number has a 95% confidence interval over documents, and paired tests say whether the
  differences are significant.

## 6. What to bring back

Only `work/report/` - after `python -m mrz.private scan` passes:

```bash
python -m mrz.private scan               # must end with "leak scan passed"
```

It contains: `env.json`, `intake.json`, `prepare.json`, `finetune_ocr.json`,
`finetune_det.json`, `benchmark.json`, `benchmark.md`, `export.json`, `collect.json` (if collected), and from the notebook
`e2e_breakdown.json` and `figures/*.png`. Aggregate numbers only. Never bring back the notebook
file itself with outputs: its optional failure gallery shows company images and MRZ text.

The fine-tuned models (`work/onprem_only/runs/*/checkpoints/best.pt`, `onprem_only/onnx/`) were
trained on company data: whether they may leave the premises is a company decision.

## 7. Troubleshooting

| Symptom | Cause / fix |
|---|---|
| `verify_bundle.py` reports changed/missing files | re-transfer the zip; do not edit files in the bundle |
| pip install fails while building `onnx` (or `cmake`, `scikit-build-core`, "Unknown classifier") | the index has that package only as source. Use `pip install --prefer-binary ...`. If the index has no Windows wheel of onnx / onnxruntime for your Python at all (check: `pip download onnx onnxruntime --only-binary=:all: --no-deps -d tmp`), ask for the `cp3XX-win_amd64` wheels to be added, or copy them over and `pip install <file>.whl`. Meanwhile install without `export`: everything runs, and the export step reports itself as skipped |
| intake: many rows "image file not found" | `image_path` must be relative to `images_root` |
| intake: "line count/length matches no ICAO layout" | MRZ lines with spaces or missing fillers; one line per column |
| prepare: few `aligned` images | very hard images, or MRZ text not matching the image; check a few on-prem |
| finetune-ocr: CUDA out of memory | `ocr_finetune_overrides: {batch_size: 32}` (or 16) |
| finetune-ocr on CPU too slow | `finetune_subset: 0.25` and `ocr_finetune_overrides: {max_steps: 1000}` |
| scan fails (`PrivacyLeakError`) | a report file contains text from the company CSV. The error names the file, the kind (MRZ line, document number, name, document id, image file name / id) and the line, never the value. Do not transfer that file; look at that line on-prem. Names match whole words only, so a name inside an ordinary word ("ABEL" in "labels") is not a hit |

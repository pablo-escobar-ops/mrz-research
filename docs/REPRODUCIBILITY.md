# Reproducibility

Every reported number must be traceable to the exact code, environment, configuration and
input data that produced it, and re-creatable by following this document. Results are listed
in `docs/RESULTS.md`; tests and validations in `docs/TESTING.md`.

## What every run records

A run directory (`MyDrive/mrz/runs/<YYYYmmdd-HHMMSS>_<name>_<sha7>/`, created by
`mrz.utils.run.start_run`) holds:

| File | Contents | Answers |
|---|---|---|
| `config.resolved.yaml` | the fully merged, validated config (pydantic, `extra="forbid"`) | which settings |
| `sessions.jsonl` | one line per start or resume: UTC time, `resumed`, git commit + dirty flag, Python, platform, GPU, **every installed package with its version** | which code and environment, including across Colab disconnects |
| `requirements.freeze.txt` | the latest session's packages as `name==version` | `pip install -r` to rebuild the environment |
| `diffs/session-<n>.patch` | `git diff HEAD`, only when the code had uncommitted changes | the exact code even if it was never committed |
| `inputs.json` | per session, sha256 + size of every input file: cache indexes and their provenance, manifests, init checkpoints, fonts | which data; a resumed session that sees changed inputs logs a warning |
| `train.log` | full log of every session | what happened |
| `checkpoints/{last,best}.pt` | model, optimizer, scheduler, scaler, RNG states, step, best metric, config | resume and evaluation |
| `metrics.json`, `test_*.json`, `*_predictions.jsonl` | validation/test metrics (test JSONs embed the fingerprints of their test data and the commit), per-sample predictions (public data only) | the numbers, and per-sample evidence for paired tests |

The run directory name carries the commit (`_sha7`). Before `1decd58` it was always `_nogit`;
those runs are listed in `docs/RESULTS.md` with their recovered commits.

## Data lineage

```
Smart Engines FTP (MD5-verified while downloading / streaming)        notebook 01
  -> MyDrive/mrz/data/raw_archives/<dataset>.tar                       raw images, uncompressed tar
  -> MyDrive/mrz/data/manifests/<dataset>.jsonl                        notebooks 01 / 04
       + <dataset>.jsonl.provenance.json                               sha256, commit, PrepareConfig
  -> crops/<dataset>.tar  (index.jsonl + .provenance.json inside)      notebook 02, OCR line crops
  -> VM: det_cache/<dataset>/ (index.jsonl + .provenance.json)         ensure_cache, every session
  -> run inputs.json                                                   fingerprints of the above
```

- **Manifests are deterministic** given the raw data and code: splits are by document, from a
  seeded hash (`split_seed`, `configs/data/prepare.yaml`); a leakage check runs on every build.
- **Caches are deterministic** given the manifest, config and library versions (OpenCV JPEG
  encoder). The detector cache is not stored; its provenance sidecar pins the manifest it was
  built from.
- Dataset sources, licences, checksums and counts: `docs/DATA_CARD.md`.
- Private data never leaves the premises (CLAUDE.md) and is out of scope here.

## Environment

| Where | Python | Torch | Pinned how |
|---|---|---|---|
| Colab (training, benchmark) | 3.13 | preinstalled (2.11.0+cu130 on 2026-10-26) | not reinstalled (CLAUDE.md); every session's full package list is in `sessions.jsonl` |
| Local development | 3.10.11 | CPU wheel | `pip install -e ".[dev,train,export]"` |
| CI | 3.10 and 3.13 | CPU wheel | `.github/workflows/ci.yml`; each job uploads its `pip freeze` |

Lint and type tools are pinned exactly (`ruff==0.17.1`, `mypy==2.4.0`). Runtime dependencies
have lower bounds only, because Colab ships its own builds; exact versions are therefore
**recorded per run** rather than prescribed. To re-create a run's environment:
`pip install -r <run>/requirements.freeze.txt` (on a matching Python and CUDA).

## Determinism

- `seed_everything(cfg.seed)` at every entry point (training, benchmark); seeds live in the
  configs (all 0). Data-loader workers are seeded per worker; checkpoints store all RNG states
  so a resumed run continues the same random streams.
- Not bit-exact on GPU: `cudnn.benchmark = True` (fixed input sizes), AMP fp16, and CTC's CUDA
  backward are non-deterministic. Expect re-trained models to land within about ±1 point of
  the reported validation metrics, not on identical numbers.
- Evaluation is deterministic given a checkpoint (fixed crop windows, no augmentation, greedy
  CTC decoding), up to fp16 rounding on the GPU; the ONNX fp32 path matches PyTorch within
  7.5e-5 in probability (`docs/TESTING.md`, V8 and notebook 06 section 5).
- Bootstrap intervals use a fixed seed (`cluster_bootstrap_ci(seed=0)`).

## Reproducing the results end to end

Prerequisites: a Google account with Drive space (~10 GB), a fine-grained GitHub token for the
private repo (`notebooks/_bootstrap.md`), Colab (CPU runtime for 01/02/04, T4 for 03/05/06).
Every notebook starts with the Drive mount and the verbatim bootstrap cell (clones/pulls `main`).
To reproduce a specific registry entry on its original code, push a branch at that entry's
commit (`git branch repro-<sha7> <sha> && git push origin repro-<sha7>`) and set `BRANCH` in the
bootstrap cell to it, on a fresh VM. (`git clone --branch` takes branch or tag names, not
commit hashes, and the bootstrap's `git pull --ff-only` needs a branch.)

| Step | Notebook | Config | Produces | Check against |
|---|---|---|---|---|
| 0 | `00_environment_check` | – | environment report | GPU visible, packages import |
| 1 | `01_prepare_data` (CPU) | `configs/data/prepare.yaml` | raw archives, manifests | DATA_CARD counts (MIDV-2020 29,349; MIDV-500 4,500; MIDV-LAIT 700) |
| 2 | `02_build_ocr_crops` (CPU) | `configs/ocr/crops.yaml` | `crops/*.tar` | visual QA cells |
| 3 | `03_train_ocr` (T4, ~8 h) | `configs/ocr/svtrv2_t_stage{1_synth,2_midv2020}.yaml` | OCR runs | RESULTS: stage-1 val line acc ≈ 73.7%, stage-2 ≈ 90.0% (±1) |
| 4 | `04_build_det_cache` (CPU, optional) | `configs/detect/cache.yaml` | refreshed manifests, visual QA | QA cells |
| 5 | `05_train_detectors` (T4, ~6 h) | `configs/detect/{dinov2_s,mnv3_unet}.yaml` | detector runs + test JSONs | RESULTS detector table (±1–2 points) |
| 6 | `06_benchmark_pipeline` (T4, ~1.5 h) | `configs/pipeline/benchmark.yaml` | benchmark run | RESULTS E2E table; numbers inside the bootstrap intervals |

Locally, the test suite and the data validations reproduce everything that does not need a GPU:
`pytest -q` and `MRZ_DATA_ROOT=<data> pytest -m data` (`docs/TESTING.md`).

## Auditing a result

1. Find the run in `docs/RESULTS.md`; open its directory.
2. Code: `sessions.jsonl` → commit per session; if `dirty`, read `diffs/session-<n>.patch`.
   `git checkout <commit>` (+ `git apply` the patch) gives the exact code.
3. Inputs: `inputs.json` → compare the sha256 of manifests/caches/checkpoints with the files on
   Drive (`mrz.utils.provenance.sha256_file`); the manifest's `.provenance.json` names the
   commit that built it.
4. Environment: `requirements.freeze.txt` (latest session) or the session's `packages`.
5. Numbers: `metrics.json` / `test_*.json`, per-sample `*_predictions.jsonl`.

## Known limits

- Runs before 2026-10-26 lack sessions, inputs and freezes; their commits are recovered from
  notebook output or unknown (RESULTS.md).
- Colab's preinstalled packages change over time; an old run can be audited exactly, but
  re-running it later may use newer torch/CUDA unless its freeze is installed.
- The raw archives on Drive are the single stored copy of the prepared datasets; re-creating
  them means re-downloading from the FTP server (hours; MD5-verified). Back them up if Drive
  space allows.
- The OpenOCR pretrained weights come from a Google Drive folder we do not control; their
  sha256 is recorded in `inputs.json` of every run that starts from them.

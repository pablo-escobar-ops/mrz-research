# CLAUDE.md

Guidance for Claude Code (and humans) working in this repository.

## Project goal

Build an **on-device (mobile) MRZ reading pipeline** using the approach of:

> Eberdorfer & Brandmayr, *An On-Premise Deep-Learning Pipeline for Robust Machine-Readable-Zone
> Extraction from Real-World Identity-Document Images* (UAS Technikum Wien).
> PDF in the repo root.

We **adopt the paper's winning choices**. We do not re-run its comparative study. The paper
already established that a modern segmentation detector + an MRZ-adapted **SVTRv2-CTC**
recognizer, trained synthetic → real, is the right recipe. We only train more than one
candidate where there is a real choice to make for *our* use case (mobile).
Proprietary-data fine-tuning comes later and is out of scope for now.

- Paper spec and reference numbers: `docs/PAPER_REFERENCE.md`
- Phased plan with exit criteria: `docs/IMPLEMENTATION_PLAN.md`
- Deviations from the paper and details the paper leaves unspecified: `docs/DEVIATIONS.md`

## Pipeline

```
full image -> (1) MRZ detection: binary segmentation -> mask
           -> (2) block extraction + rectification: largest CC -> quad -> perspective warp (fallback: rotated bbox)
           -> (3) line splitting: aspect ratio >= 7.5 -> 2 lines (TD2/TD3), else 3 lines (TD1)
           -> (4) MRZ OCR: SVTRv2 + CTC, alphabet [0-9A-Z<], 48x1024 input, max length 44
```

## Decisions already made (do not re-litigate)

| Topic | Decision |
|---|---|
| Framework | **PyTorch only.** SVTRv2 comes from OpenOCR (PyTorch). No PaddlePaddle. |
| OCR | **SVTRv2-CTC only.** No generic-OCR baselines. Training: OpenOCR pretrained → Syn-MRZ → MIDV-2020. |
| Detection candidates | **DINOv2-S** (frozen backbone + head; the paper's practical pick) **vs. a MobileNetV3-encoder U-Net** (mobile-sized). Both are trained, and the winner is chosen on accuracy *and* ONNX size/latency. HED-MRZ, U-Net-R50 and DINOv3-L are **not** built. |
| Benchmark | One protocol: **train on MIDV-2020, test on MIDV-500 and MIDV-LAIT** (the paper's Exp 2, used as the sanity reference). |
| Deployment | **Android + iOS via ONNX** (ONNX Runtime Mobile). Every deployable model needs a PyTorch↔ONNX parity test. |
| Execution | Training and eval run in **`.ipynb` notebooks on a remote Colab runtime** (Kaggle is the fallback). **All logic lives in `src/mrz/` and is imported by the notebook.** Notebooks contain only setup, config and calls. |
| Private data | **Never leaves the premises.** It is never uploaded to Colab, Kaggle, Drive or any cloud. It is a deferred phase. |
| Tracking | Run directories + TensorBoard. No SaaS trackers. |
| Python | Local **3.10.11** (`C:\Users\escob\AppData\Local\Programs\Python\Python310`). **Colab runs Python 3.13** (observed 2026-10). Write for `>=3.10` and avoid 3.11+-only features (`typing.Self`, `tomllib`, `StrEnum`, `ExceptionGroup`). Check that new dependencies ship 3.13 wheels, and avoid modules removed in 3.12/3.13 (`imp`, `distutils`, `cgi`, …). |

## Repository layout

```
mrz-research/
├── CLAUDE.md
├── pyproject.toml              # deps + tool config (ruff, mypy, pytest)
├── configs/                    # YAML experiment configs, validated by pydantic models
├── src/mrz/                    # the installable package, imported by notebooks
│   ├── core/                   # ICAO 9303: alphabet, formats, check digits, parsing (pure Python)
│   ├── eval/                   # metrics (IoU, oriented-box F1, CER, PCR, accuracy), paired stats
│   ├── data/                   # MIDV adapters, manifests, splits, datasets, transforms
│   ├── synth/                  # Syn-MRZ synthetic line generator
│   ├── detect/                 # DINOv2-S head, MobileNetV3 U-Net, losses, training
│   ├── geometry/               # mask -> quad -> rectify, line splitting (OpenCV/NumPy, no torch)
│   ├── ocr/                    # SVTRv2-CTC model, CTC codec, preprocessing, training
│   ├── pipeline/               # end-to-end inference (torch + onnxruntime backends)
│   ├── export/                 # ONNX export, quantization, parity, latency benchmark
│   ├── utils/                  # logging, seeding, config loading, device, run dirs, checkpoints
│   ├── private/                # on-prem proprietary-data workflow (python -m mrz.private)
│   ├── bundle.py               # builds/verifies the on-prem zip (notebook 08)
│   └── colab.py                # runtime helpers used by notebooks (Drive, paths, env report)
├── notebooks/                  # thin .ipynb drivers: bootstrap cell + config + function calls
├── tests/                      # pytest, mirrors src/mrz/, runs locally on CPU without datasets
├── third_party/                # licences of vendored code (OpenOCR, Apache-2.0)
├── docs/
├── data/                       # GITIGNORED
└── runs/                       # GITIGNORED
```

## Commands (local, Git Bash)

```bash
"/c/Users/escob/AppData/Local/Programs/Python/Python310/python.exe" -m venv .venv
source .venv/Scripts/activate
pip install -e ".[dev]"             # extras: dev, train, export
ruff format . && ruff check . --fix
mypy
pytest -q                           # CPU-only; no datasets needed
```

Remote: private repo `https://github.com/pablo-escobar-ops/mrz-research` (branch `main`).
There is no SSH key on this machine, so push over HTTPS with the `gh` credentials (global git
config stays untouched):
```bash
git -c credential.helper= -c "credential.helper=!gh auth git-credential" push
```

## Notebook workflow (remote Colab runtime)

- The notebook file lives in this repo but its kernel runs on the Colab VM (driven from VS Code
  via the Colab extension), so the package must be installed **on the VM**. Every notebook
  starts with a `drive.mount` cell, then the standard bootstrap cell: clone or pull the repo,
  `pip install -e .`, and drop cached `mrz` modules for hot reload. Copy it verbatim from
  `notebooks/_bootstrap.md`. **Do not use `%autoreload`**: it is broken on Colab's Python 3.13.
- Notebook outputs are never committed. Strip them before committing (nbstripout), because
  they can contain data samples.
- Code changes reach Colab through git: edit locally → push → re-run the bootstrap cell
  (it pulls).
- Notebooks call public functions such as `mrz.ocr.train.train(cfg)` or
  `mrz.eval.text_metrics.summarize(...)`. A notebook never defines models, losses, datasets or
  metrics.
- Persistent outputs (runs, checkpoints, processed data) go to Drive via
  `mrz.colab.resolve_paths()`. The Colab VM disk is ephemeral.

## Coding standards

- **Style:** `ruff format` + `ruff check` (E, F, W, I, B, UP, N, SIM, PTH, RUF, D with the Google
  convention). Line length 100.
- **Types:** full hints on public functions. `mypy --strict` for `core`, `eval`, `geometry`.
  Use `numpy.typing.NDArray` and document shape/dtype in docstrings (`(H, W) uint8`).
- **Configs:** YAML → **pydantic v2** models (`extra="forbid"`) via `mrz.utils.config`. No magic
  numbers: hyperparameters live in configs. Values the paper doesn't specify are marked
  `# NOT IN PAPER` and logged in DEVIATIONS.
- **Layering:** `core`, `eval` and `geometry` never import torch. They are the reference for the
  Kotlin/Swift port. Dependencies point inward: `pipeline -> {detect, ocr, geometry} -> core`.
  Heavy deps (torch, cv2) are imported only in the modules that need them.
- **Logging:** stdlib `logging` via `mrz.utils.logging.get_logger`. No `print` in `src/`.
  Never log raw MRZ strings or images from private data.
- **Progress:** every long-running function (downloads, extraction, archiving, cache builds,
  training/eval loops) shows a tqdm bar via `mrz.utils.progress` (`track`, `bar`, `byte_bar`).
  Logging records the milestones, and the bar shows liveness.
- **Third-party code:** vendored files keep their licence header and attribution, plus a copy of
  the licence under `third_party/` (e.g. `mrz/ocr/svtrv2.py` ← OpenOCR, Apache-2.0).
- **Errors:** specific exceptions from `mrz.core.errors`, never bare `except`. Pipeline stages
  return typed results with a failure reason instead of `None`.
- **Value objects:** `@dataclass(frozen=True, slots=True)`.
- **Paths:** `pathlib.Path`, resolved from config or the env vars `MRZ_DATA_ROOT` / `MRZ_RUNS_ROOT`.
- **Reproducibility:** `seed_everything()` at every entry point. Each run dir stores the resolved
  config, git sha, environment info and manifest hashes.
- **Tests:** unit tests for everything in `core`, `eval` and `geometry` (hand-computed
  expectations). Models get shape and overfit-one-batch tests marked `slow`, skipped when torch
  is absent.

## Data handling rules

1. `data/raw/` is immutable and written only by download code. Derived data goes to
   `interim/`/`processed/` and must be reproducible.
2. Everything is manifest-driven (one row per image: path, size, dataset, doc_id, format,
   MRZ quad, line texts/quads, flags, split). Code never trusts directory listings. Each
   manifest file has a `.provenance.json` sidecar (file sha256, building commit, settings);
   per-image hashes are not stored (raw archives are MD5-verified at download).
3. Splits are made **by document identity**, never by frame. A leakage test enforces this.
4. Nothing under `data/` or `runs/` is committed. Public-data checkpoints are shared via Drive.
5. Record each dataset's source URL, licence and checksum in `docs/DATA_CARD.md`.
6. Private data (future): on-prem only, aggregate-only reporting, MRZ text treated as PII.

## Free-GPU constraints

Colab free gives a T4 16 GB with sessions of ≤ ~12 h and random disconnects. So:
- **Training is resumable** from atomic checkpoints (model, optimizer, scheduler, scaler, RNG,
  step) written to Drive.
- Use AMP fp16 and gradient accumulation.
- Build preprocessed shards once and copy them from Drive to the local VM disk at session start.
  Don't train directly off Drive I/O.
- Don't reinstall torch on Colab. Use the preinstalled build.

## Reproducibility and documentation (required)

- **CI must be green** before merging (`.github/workflows/ci.yml`: pre-commit hooks, mypy and
  pytest on Python 3.10 and 3.13). Run `pre-commit install` once per clone.
- **Every run** goes through `mrz.utils.run.start_run` and fingerprints its input files with
  `RunContext.record_inputs` (manifests, cache indexes, init checkpoints). Data artefacts made
  outside runs get a `<file>.provenance.json` sidecar (`mrz.utils.provenance.write_sidecar`).
- **Every reported number** has a row in `docs/RESULTS.md` (run id, commit, config, status),
  including failed or superseded runs. No number in `docs/` without a source there.
- **Every validation** outside the unit tests (real-data checks, measurements, performance
  investigations) gets a dated row in `docs/TESTING.md`. If it guards a claim that could
  regress, make it a `data`-marked test under `tests/validation/`.
- Update `docs/MODEL_CARD.md` when a deployed model, its numbers or its known limitations change.
- Lint/type tools are pinned (`pyproject.toml` `[dev]` = `.pre-commit-config.yaml`); bump both
  together.

## Workflow notes for Claude

- Re-read the relevant section of `docs/PAPER_REFERENCE.md` before implementing a component.
- Keep the checkboxes in `docs/IMPLEMENTATION_PLAN.md` current.
- Report results against the paper's reference numbers and state the gap.

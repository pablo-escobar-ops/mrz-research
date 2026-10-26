"""On-premises workflow for proprietary data (Phase 10; CLAUDE.md: private data never leaves).

``python -m mrz.private <step>`` runs, on the company machine: environment check, intake of
the company's dataset, line localization and caches, fine-tuning, the baseline-vs-fine-tuned
benchmark and ONNX export. Everything with MRZ text or images stays under
``<workdir>/onprem_only/``; ``<workdir>/report/`` holds aggregates only and is scanned for
leaks before it may be transferred. Runbook: ``docs/PRIVATE_RUNBOOK.md``.
"""

# Arithmetic-assisted review

Read [PLAN.md](PLAN.md), [DEVELOPMENT_LOG.md](DEVELOPMENT_LOG.md), and [STATUS.json](STATUS.json). The main instructions are in [REPRODUCIBILITY.md](../../REPRODUCIBILITY.md).

Run `python test_stage1.py` from this directory. The 25 tests include a deliberate case where correct arithmetic solves the wrong quantity; tool acceptance is not semantic verification.

The source interface passed to model review and checking contains no gold labels. Grading/feedback construction uses benchmark labels offline. Raw/filtered review use extra inference; calculator variants share exact filtered drafts. Bare assertions are filtered by narrow benchmark templates, not a general detector.

Study v1 is the retained prompt. Its validation selection is frozen. Study v2 documents a development-only prompt revision rejected for worse formatting reliability; it never opened validation or test data. Output caches are excluded from this repository, but full per-question decision traces and source histories are retained.

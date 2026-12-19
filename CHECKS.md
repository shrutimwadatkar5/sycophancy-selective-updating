# Checks before publication

Checked 19 December 2026 from the assembled repository directories:

- Arithmetic-review functional checks: **25 passed**.
- Geometry mathematical/random-transformer integration checks: **14 passed**.
- Included geometry `experiment.py` and retained arithmetic `protocol.py` match their executed source files byte for byte.
- Dataset hashes and split isolation are checked by the test suites/loaders.
- Final research-overview PDF: **3 pages**, generated with ReportLab and rendered/visually inspected using Poppler. This is not verification in Microsoft Word.
- An explicit file allowlist excludes model weights, environment folders, SSH material, operational scripts, and the private email draft. A marker/type scan checks the assembled artifacts before publication; this is not a guarantee about all possible secret formats.

Functional tests do not establish behavioral effectiveness. A small local pretrained backend smoke checked API compatibility only. Empirical claims require completed A100 manifests; consult the individual experiment reports and statuses.

The literature check is focused, not exhaustive. GeoSteer's current abstract was verified, while full-text fetches failed during this session; that boundary is recorded in the source audit.

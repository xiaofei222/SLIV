# Release checks

Date: 2026-12-17.

- 47 CPU unit tests passed using Python 3.10, jsonschema 4.23.0, pytest 9.2.0,
  and the available Pillow installation.
- All 29 Python files compiled successfully.
- The synthetic paired-score example completed successfully and selected `b2`.
- The single-image inference command's argument/help interface was checked.
- The 23 copied implementation and test files matched the retained source
  SHA256 hashes. See `SOURCE_MANIFEST.json`.
- Upload preparation excludes Python caches, original datasets, model weights,
  experiment logs, server snapshots, and credentials.

GPU inference and full benchmark evaluation were not performed for this code
packaging release. Unit-test results are implementation checks, not REC
benchmark measurements.

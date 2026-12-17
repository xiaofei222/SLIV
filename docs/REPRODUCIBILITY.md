# Reproducibility and release scope

This is the first public core-code release. It is not a copy of the private
server snapshot. Original implementation files are byte-for-byte copies of
the retained project source, as documented in SOURCE_MANIFEST.json.

The published CLI wrappers are new packaging code. They keep the original
parser prompt, validation, target recovery, WEV prompt, renderer, completion
scoring, and CRMV rule. The public code uses the original internal names
SOLO/C5 for the single-box/multi-box views.

The original detector wrapper has default thresholds of 0.25. The inference
entry point explicitly supplies the paper's 0.2 thresholds. It sorts proposals
by detector score, retains ten, and activates five. Do not silently substitute
the wrapper defaults when comparing with the paper.

CPU tests use fake text generators or scores to check implementation behavior.
These fixtures are not benchmark results. The score-file selection example is
synthetic and makes no claim about experimental accuracy.

No model inference, model-weight download, paid GPU run, or full benchmark
evaluation was performed to prepare this release. The new single-image CLI
must be validated in a CUDA inference environment before treating its outputs
as a reproduction of a published experiment.

This release does not bundle benchmark manifests, original annotations,
images, frozen prediction caches, or server-specific orchestration. To evaluate
a standard split, preserve official expression and image IDs, use the same
candidate pool for every selector, and evaluate predictions against official
ground truth separately. This repository currently provides the core modules
and single-image entry point, not a one-command reproduction of all tables.

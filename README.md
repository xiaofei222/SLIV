# SLIV

**Stage-Specific Language Interfaces and Evidence-Based Candidate Verification
for Training-Free Referring Expression Grounding**

Siyu Zhan, Yutao Jin, Junyong Zhai  
School of Automation, Southeast University

SLIV localizes the object described by a referring expression using frozen
pretrained models. SAP constructs a validated target query for proposal
discovery, WEV evaluates candidates using the complete expression, and CRMV
combines their relative margins in two visual contexts.

## Code release

This initial release contains the original SAP parser, WEV prompt and image
renderer, Qwen3-VL and Grounding DINO wrappers, and the CRMV selection rule.
The copied implementation files are unchanged. Their SHA256 hashes are listed
in [SOURCE_MANIFEST.json](SOURCE_MANIFEST.json).

The command-line examples provide a small public interface to these modules.
They do not depend on private experiment caches or server paths. Full benchmark
orchestration and archived per-expression results are not part of this initial
release. See [docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md) for the exact scope.

## Installation and CPU checks

Use Python 3.10 or later. From the repository root:

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -q
python -m scripts.select_from_scores --input examples/candidate_scores.json
```

The example JSON contains **synthetic demonstration scores**, not measurements
from the paper. The selection example and unit tests do not require a GPU,
model downloads, or a dataset.

## Inference on your own image

Install CUDA-compatible PyTorch and torchvision using the official PyTorch
instructions, then install the inference dependencies:

```bash
python -m pip install -r requirements-inference.txt
```

Obtain the models from their official repositories. The recorded revisions are:

| Model | Repository | Revision |
|---|---|---|
| Detector | IDEA-Research/grounding-dino-tiny | a2bb814dd30d776dcf7e30523b00659f4f141c71 |
| Parser and verifier | Qwen/Qwen3-VL-4B-Instruct | ebb281ec70b05090aa6165b016eac8ec08e71b17 |

Pass **existing local model directories** and configure `HF_HOME` for the
Transformers cache. For example, on Linux:

```bash
export HF_HOME="$PWD/.cache/huggingface"
python -m scripts.infer \
  --image /path/to/image.jpg \
  --expression "the person holding a phone" \
  --qwen-dir /path/to/Qwen3-VL-4B-Instruct \
  --detector-dir /path/to/grounding-dino-tiny \
  --output outputs/prediction.json
```

The example fixes both detection thresholds at 0.2, retains at most ten
proposals, and verifies the top five. Each candidate is evaluated with its ROI
and the full image. The single-box view marks only that candidate; the multi-box
view also marks the other active candidates. `z_SOLO` and `z_C5` in the original
implementation correspond to the single-box and multi-box scores, respectively.
CRMV selects the candidate using the worst relative margin across these views.

The new command-line wrapper has CPU-level checks only. GPU inference and the
full published benchmarks have **not** been rerun for this packaging release.

## Layout

```text
src/constraints/                 Original SAP parser and validation
src/baselines/                   Original WEV prompt, scorer, and renderer
src/mllm/                        Original Qwen3-VL client
src/detector/                    Original Grounding DINO wrapper
scripts/context_robust_v3/c3/     Original CRMV selector
scripts/infer.py                 Single-image inference entry point
scripts/select_from_scores.py    CPU selection from paired candidate scores
tests/                          CPU tests
examples/                       Synthetic input for the selection example
```

## License

The authors' code is released under the [MIT License](LICENSE). External
models and datasets retain their own licenses. See [THIRD_PARTY.md](THIRD_PARTY.md).

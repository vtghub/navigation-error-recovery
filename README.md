# Drift-Sense

Reproducible synthetic-data generation and localization tooling for the
**Drift-Sense: AI-Powered Navigation-Error Recovery for Wafer Inspection
Tools** hackathon problem.

## Phase 1: generate labelled synthetic data

Create a mixture of DRAM- and FinFET-style reference/search pairs:

```powershell
python generate_dataset.py --architecture both --num-pairs 40 --output-dir data/synthetic --seed 2026
python validate_dataset.py --dataset-dir data/synthetic
```

The generator produces:

- `references/*.png`: 1000 x 1000 high-magnification grayscale reference
  captures;
- `searches/*.png`: 1000 x 1000 low-magnification search captures;
- `metadata.json`: architecture, generation parameters, and the true center
  coordinates for every pair.

The two images are captured with independent noise. Search images deliberately
use stronger noise. Both styles include blur, small scale/rotation mismatch,
and SEM-inspired edge brightening.

## Development checks

```powershell
python -m unittest discover -s tests -v
```

The next phases will add classical baselines, a learned localizer, training,
and submission packaging.

## Phase 2: run and measure the baseline

```powershell
python infer.py --reference data/synthetic/references/0000_dram.png --search data/synthetic/searches/0000_dram.png
python benchmark.py --dataset-dir data/synthetic --output results/baseline.json
```

The baseline scans a small range around the known 10x scale relationship using
zero-mean normalized cross-correlation.  Near-tied candidates are resolved by
the problem statement's nearest-search-center rule.  It is intentionally kept
as a reproducible benchmark, not the final approach for severe periodicity.

## Phase 3: train the ambiguity-aware re-ranker

```powershell
python train_reranker.py --dataset-dir data/synthetic --output-weights models/reranker.json
python infer.py --weights models/reranker.json --reference data/synthetic/references/0000_dram.png --search data/synthetic/searches/0000_dram.png
```

This portable ML component learns to score periodic candidates from raw and
gradient correlation, contrast and edge consistency, and rotation agreement.
It is trained with true-location examples plus difficult retrieval negatives.
For an experimental nonlinear scorer, add `--model mlp` and use a separate
weights filename; benchmark it on held-out data before replacing the baseline.

## Phase 3: optional Siamese CNN

The dependency-free MLP remains the runnable default. For the higher-capacity
model, prepare hard-negative records and train in a PyTorch GPU environment:

```powershell
python prepare_siamese_manifest.py --dataset-dir data/v2/train --output artifacts/train-candidates.jsonl
pip install -r requirements-cnn.txt
python train_siamese.py --manifest artifacts/train-candidates.jsonl --output-weights models/siamese-cnn.pt --export-onnx models/siamese-cnn.onnx --device cuda
python infer_siamese.py --weights models/siamese-cnn.pt --reference <reference.png> --search <search.png>
python benchmark_siamese.py --weights models/siamese-cnn.pt --dataset-dir data/v2/heldout --output results/siamese-heldout.json
```

The CNN scores the reference/query and each coarse candidate jointly, then
predicts a local `(dx, dy)` refinement. It is deliberately separate from
`infer.py` until it has passed the same held-out benchmark and clean-machine
reproducibility checks as the baseline.

Its trainer uses balanced candidate sampling because true sites are rare among
the periodic hard negatives; do not compare an unbalanced CNN smoke run to the
MLP baseline.

## Phase 4: evidence and visuals

```powershell
python stratify_results.py --dataset-dir data/v2/heldout --results results/heldout-v2.json --output results/heldout-v2-stratified.json
python make_visual_report.py --dataset-dir data/v2/heldout --benchmark results/heldout-v2.json --sample-id <sample_id> --output results/<sample_id>.png
```

Use one correct localization and one representative failure in the presentation;
do not report an aggregate score without its degradation and architecture split.

## Final smoke check

```powershell
python verify_submission.py
```

This creates a temporary generated dataset, validates it, and confirms the
committed default weights load through the evaluator-facing `infer.py` command.

## Submission workflow

The evaluator-facing entry point is `infer.py`; it always emits one `(x, y)`
coordinate. Pass `--weights models/reranker.json` to use the trained model; if
weights are absent it runs the documented classical baseline. See
`SUBMISSION_CHECKLIST.md` for the reproducibility and presentation handoff, and
`references.md` for the required augmentation citations.

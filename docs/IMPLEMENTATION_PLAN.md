# Drift-Sense implementation plan

Status keys: `not started`, `in progress`, `blocked`, `complete`.

## Delivery plan

| Phase | Status | Objective | Evidence / exit criterion |
|---|---|---|---|
| 0. Repository workflow | complete | Maintain `feature -> develop -> main` promotion and tracked GitHub branches. | Current work starts on `feature/submission-readiness`; remote branches track the initial baseline. |
| 1. Data protocol | complete | Generate reproducible moderate training and stronger held-out profiles with recorded transforms. | `metadata.json` includes noise, blur, rotation, scale, and profile; validator passes. |
| 2. Portable localizer | complete | Deliver synthetic generator, coarse retrieval, MLP reranker, sub-pixel peak fit, and confidence separation. | `infer.py`, `benchmark.py`, tests, and smoke verification pass. |
| 3. Deep localizer | complete (CPU baseline) | Provide candidate manifest, balanced Siamese CNN training, direct CNN inference, benchmark, and optional ONNX export. | CPU training and benchmark paths run; CNN remains experimental until it beats MLP. |
| 4. Candidate-quality improvement | in progress | Mine hard negatives, broaden controlled data coverage, and improve final ranking without sacrificing evaluator latency. | Improvement over the MLP on a locked held-out profile. |
| 5. Calibration and safety | not started | Calibrate confidence, set an escalation threshold, and report risk/coverage. | Held-out reliability table and deterministic reject policy. |
| 6. Final evidence package | not started | Produce final metrics, 30+ outputs, success/failure visuals, video script, and submission-slide source. | Reproducible evidence bundle referenced from README. |
| 7. Release gate | not started | Re-run clean-environment validation, version artifacts, promote feature to develop then main, and sync GitHub. | `verify_submission.py` passes; tagged/pushed release commit. |

## Promotion rule

1. Work only on a `feature/<topic>` branch.
2. Run the relevant tests and evidence command before committing.
3. Promote via fast-forward or reviewed pull request: feature -> `develop`.
4. Promote `develop` -> `main` only after the release gate passes.
5. Update `docs/MEMORY.md` and all diagrams whenever a phase state changes.

## Locked comparison protocol

The current portability baseline is the MLP in `models/reranker.json`.
Candidate improvements must use the same held-out dataset, tolerance, and
benchmark command as the baseline. A model may be promoted only when it
improves within-10-pixel accuracy without an unacceptable latency increase.

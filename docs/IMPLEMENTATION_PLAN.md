# Drift-Sense implementation plan

Status keys: `not started`, `in progress`, `blocked`, `complete`.

## Delivery plan

| Phase | Status | Objective | Evidence / exit criterion |
|---|---|---|---|
| 0. Repository workflow | complete | Maintain `feature -> develop -> main` promotion and tracked GitHub branches. | Current work starts on `feature/submission-readiness`; remote branches track the initial baseline. |
| 1. Data protocol | complete | Generate reproducible moderate training and stronger held-out profiles with recorded transforms. | `metadata.json` includes noise, blur, rotation, scale, and profile; validator passes. |
| 2. Portable localizer | complete | Deliver synthetic generator, coarse retrieval, MLP reranker, sub-pixel peak fit, and confidence separation. | `infer.py`, `benchmark.py`, tests, and smoke verification pass. |
| 3. Deep localizer | complete (CPU baseline) | Provide candidate manifest, balanced Siamese CNN training, direct CNN inference, benchmark, and optional ONNX export. | CPU training and benchmark paths run; CNN remains experimental until it beats MLP. |
| 4. Candidate-quality improvement | complete | Add measured candidate-coverage diagnostics and a controlled rotation-aware retrieval preset. | Recall improved from 50.0% to 93.3% within 10 px, but the MLP configuration was not promoted: 6.7% end-to-end accuracy and 10.3 s mean latency. |
| 5. Calibration and safety | complete | Calibrate confidence, set an escalation threshold, and report risk/coverage. | `calibrate_confidence.py` yields a 0.999987 threshold for 100% precision on 1/30 accepted hard-profile pairs; all other cases escalate. |
| 6. Final evidence package | complete | Produce final metrics, 30 outputs, success/failure visuals, video script, and submission-slide source. | `results/evidence-manifest.json` links results, calibration, visuals, and source documents. |
| 7. Release gate | complete | Re-ran clean-environment validation, versioned artifacts, promoted feature through `develop` to `main`, and synced GitHub. | 10 unit tests and `verify_submission.py` pass; `v0.1.0`, `develop`, `main`, and the feature branch are pushed. |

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

## Phase 4 conclusion

`candidate_quality.py` confirms that multi-angle retrieval solves much of the
coarse-coverage problem on the locked hard profile (93.3% versus 50.0% within
10 px). The existing MLP was trained for the one-angle candidate distribution,
so applying it to the wider set reduced mean latency suitability (10.3 s) and
did not improve end-to-end accuracy (6.7%). The preset remains an explicit
diagnostic/robustness option, not the shipped default.

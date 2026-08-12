# Drift-Sense project memory

This is the durable, incrementally maintained record of decisions, evidence,
and current working state. Update it at the end of every implementation phase.

## Current state — 2026-08-12

- Remote: `https://github.com/vtghub/navigation-error-recovery`
- Workflow: `feature/submission-readiness -> develop -> main`; the new feature
  branch carries the remaining-phase work, while `develop` and `main` retain
  the initial implementation until release promotion.
- Repository-local Git identity: `Venu Talluri <tallurivenu@gmail.com>`.
- Default runnable model: portable NumPy MLP (`models/reranker.json`).
- Default inference: `infer.py --weights models/reranker.json`.
- Optional deep path: balanced Siamese CNN (`train_siamese.py`,
  `infer_siamese.py`, `benchmark_siamese.py`). It is not the default model.

## Decisions and evidence

| Date | Decision | Evidence / reason |
|---|---|---|
| 2026-08-11 | Use a synthetic, metadata-first data generator. | Hackathon provides no dataset; each pair requires known true location. |
| 2026-08-11 | Keep a classical coarse retriever and learned reranker. | Periodic arrays create many template-matching alternatives. |
| 2026-08-11 | Promote MLP over linear reranker. | Earlier same-profile held-out result: MLP 40.0% within 10 px vs. linear 30.0%. |
| 2026-08-12 | Add separate moderate train and harder held-out profiles. | Prevents same-distribution score from masking robustness gaps. |
| 2026-08-12 | Keep MLP as shipped fallback; do not promote CNN yet. | Hard-profile MLP and balanced CNN both reached 6.7% within 10 px; CNN reduced mean error but did not improve target accuracy. |
| 2026-08-12 | Use balanced candidate sampling for CNN. | Initial unbalanced CNN did not learn; balanced loss fell from 0.69 to 0.48. |
| 2026-08-12 | Keep rotation-aware retrieval as opt-in, not default. | Candidate recall rose from 50.0% to 93.3%, but existing MLP end-to-end accuracy stayed 6.7% and mean latency rose to 10.3 s. |
| 2026-08-12 | Calibrate the fallback conservatively on hard held-out data. | 80% target precision permits only score >= 0.999987: 1/30 pairs accepted at 100% observed precision. |
| 2026-08-12 | Assemble a reproducible evidence bundle. | `results/evidence-manifest.json` connects 30 coordinate outputs, calibration, visual evidence, and presentation/video source. |

## Latest measured results

| Dataset profile | Model | Within 10 px | Mean error | Mean latency | Status |
|---|---|---:|---:|---:|---|
| Earlier same-profile held-out | MLP | 40.0% | 200.77 px | 2.07 s | Historical baseline only |
| Hard profile `data/v2/heldout` | MLP | 6.7% | 293.43 px | 2.24 s | Portable fallback |
| Hard profile `data/v2/heldout` | Balanced Siamese CNN (10 CPU epochs) | 6.7% | 242.35 px | 2.44 s | Experimental |
| Hard profile `data/v2/heldout` | Rotation-aware retrieval + existing MLP | 6.7% | 332.46 px | 10.31 s | Not promoted |

## Known constraints and risks

- The hard-profile generalization gap is the primary technical risk.
- CPU-only CNN training is slow; a GPU run is needed for larger data and more
  epochs before considering CNN promotion.
- Rotation-aware retrieval improves candidate recall but has not improved final
  accuracy under the current reranker and increases latency substantially.
- The 80%-precision calibration policy has only 3.3% hard-profile coverage;
  it is a safe escalation mechanism, not a throughput solution.

## Next action

Release `v0.1.0` passed 10 unit tests and `verify_submission.py`; it is
promoted from `feature/submission-readiness` through `develop` to `main`.
All three branches and the tag are synchronized to the configured GitHub remote.

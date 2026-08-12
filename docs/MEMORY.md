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

## Latest measured results

| Dataset profile | Model | Within 10 px | Mean error | Mean latency | Status |
|---|---|---:|---:|---:|---|
| Earlier same-profile held-out | MLP | 40.0% | 200.77 px | 2.07 s | Historical baseline only |
| Hard profile `data/v2/heldout` | MLP | 6.7% | 293.43 px | 2.24 s | Portable fallback |
| Hard profile `data/v2/heldout` | Balanced Siamese CNN (10 CPU epochs) | 6.7% | 242.35 px | 2.44 s | Experimental |

## Known constraints and risks

- The hard-profile generalization gap is the primary technical risk.
- CPU-only CNN training is slow; a GPU run is needed for larger data and more
  epochs before considering CNN promotion.
- Rotation-aware retrieval improves candidate recall but has not improved final
  accuracy under the current rerankers and increases latency.
- Default confidence is candidate-separation confidence, not a calibrated
  probability. Calibration remains a planned phase.

## Next action

Phase 4: improve candidate quality with controlled hard-negative mining and
locked-profile evaluation, then update this record and diagrams with the result.

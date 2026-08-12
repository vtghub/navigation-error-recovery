# Drift-Sense demo-video script

Target duration: 90 seconds. This script is based only on measured repository
artifacts and should be updated if a model promotion changes the baseline.

1. **0–10 s — problem.** “Wafer-inspection tools can lose their navigation
   position after stage drift, leaving a patterned field with many visually
   plausible locations. Drift-Sense returns the original `(x, y)` location.”
2. **10–27 s — data and realism.** Show `data/v2/heldout` and metadata. Explain
   the deterministic generator records true centers, blur, noise, scale, and
   rotation across DRAM and FinFET patterns.
3. **27–45 s — architecture.** Show the architecture diagram: multi-scale NCC
   retrieves periodic candidates; a portable NumPy MLP ranks them; a quadratic
   fit provides a sub-pixel coordinate and separation score.
4. **45–60 s — successful recovery.** Show `results/0009_finfet-success.png`
   and run `infer.py` once. State that standard output is exactly one
   evaluator-ready coordinate.
5. **60–74 s — failure transparency.** Show
   `results/0017_finfet-failure.png`. Explain that difficult distribution shift
   remains visible in the evidence and is routed through a held-out confidence
   escalation policy rather than hidden.
6. **74–90 s — reproducibility and handoff.** Show the three commands in
   `results/evidence-manifest.json`, the feature-to-develop-to-main Git flow,
   and the plans, memory, and diagrams stored in `docs/`.

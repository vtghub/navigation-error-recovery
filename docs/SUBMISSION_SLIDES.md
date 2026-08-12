# Drift-Sense submission-slide source

## Slide 1 — Drift-Sense

AI-powered navigation-error recovery for wafer inspection tools. Input: a
reference image and drifted search image. Output: the recovered `(x, y)` site.

## Slide 2 — Why the task is hard

Periodic DRAM and FinFET structures generate many nearly identical correlation
peaks. Noise, blur, scaling, rotation, and contrast changes compound this
ambiguity.

## Slide 3 — Solution architecture

Use the architecture diagram in `docs/DIAGRAMS.md`: synthetic labelled data,
multi-scale normalized cross-correlation, candidate features, portable MLP
ranking, and sub-pixel coordinate refinement.

## Slide 4 — Robustness engineering

The hard profile records stronger transforms. Rotation-aware coarse retrieval
raises labelled candidate recall from 50.0% to 93.3% within 10 px, but its MLP
ranking result is not promoted because it increases latency and does not improve
end-to-end accuracy.

## Slide 5 — Honest validation and safety

Show the hard-profile benchmark and confidence calibration. The confidence score
is explicitly treated as an escalation signal, not as a probability claim.

## Slide 6 — Demo and next step

Show a success visual, a failure visual, evaluator-ready CLI output, and the
reproducibility commands. GPU training plus richer ranking features is the next
model-improvement milestone.

# Held-out experiment notes

All results below use a 40-pair generated training set and a separate 30-pair
generated held-out set. `heldout-default.json` is the authoritative report for
the shipped configuration; earlier experimental reports remain alongside it.

| Configuration | Held-out accuracy within 10 px | Mean error | Mean latency | Decision |
|---|---:|---:|---:|---|
| Linear re-ranker, default 8-scale retrieval | 30.0% | 212.30 px | 2.09 s | Superseded |
| MLP re-ranker, default 8-scale retrieval | 40.0% | 200.77 px | 2.07 s | Current runtime default |
| Learned re-ranker, 11-scale exploratory retrieval | 30.0% | 211.36 px | 3.70 s | Rejected: no accuracy gain |
| Rotation-aware 8-scale retrieval + linear re-ranker | 30.0% | 276.54 px | 5.50 s | Rejected: recall gain did not transfer |

Candidate-retrieval recall improved from 63.3% to 70.0% within 10 px under the
expanded scale sweep, and to 90.0% under a three-angle rotation sweep. The
current linear re-ranker did not convert either recall gain into accuracy. This
is an honest failure finding, not a claim of model quality. The next high-value
improvement is replacing the linear features with a compact learned Siamese
correlation model once a GPU/PyTorch environment is available.

An experimental `rotation_margin` descriptor also regressed the fast linear baseline
to 26.7% within 10 px, so the shipped re-ranker retains the earlier
five-angle `rotation_match` descriptor. The portable MLP is a better fit to
these nonlinear feature interactions and is now the default trained model.

## Hard-profile validation

The `v2` protocol trains on moderate degradations and evaluates an explicitly
harder profile (higher noise, blur, rotation, and scale variation). This is not
comparable to the earlier same-profile held-out score.

| Model | Hard-profile accuracy within 10 px | Mean error | Mean latency | Decision |
|---|---:|---:|---:|---|
| MLP re-ranker | 6.7% | 293.43 px | 2.24 s | Current portable fallback |
| Siamese CNN, balanced 10-epoch CPU run | 6.7% | 242.35 px | 2.44 s | Experimental; do not promote yet |

The CNN's loss fell from 0.69 to 0.48 and reduced mean error, but it did not
increase within-tolerance accuracy. A GPU run with more generated pairs and
longer training is needed before it replaces the MLP.

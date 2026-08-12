# Augmentation and methodology references

Use these citations in the idea-submission presentation, alongside the official
problem statement. They justify the conservative simulation choices; each
parameter range remains explicitly recorded in `metadata.json`.

1. **SEM noise and contrast.** [NIST: *Nanomanufacturing Concerns about
   Measurements Made in the SEM Part V: Dealing with Noise*](https://pmc.ncbi.nlm.nih.gov/articles/PMC11771155/)
   explains detector-signal noise and the dependence of observable SEM contrast
   on acquisition conditions. This supports independent Gaussian and
   multiplicative-noise captures, with higher search-image noise.
2. **Beam blur and vibration.** [Yang et al., *On Determination Method for
   Resolution of Secondary Electron Images in Scanning Electron
   Microscopy*](https://doi.org/10.1002/advs.202519630) models beam broadening
   with a Gaussian-like PSF and reports vibration-induced image distortion.
   This supports blur and small rotation/scale perturbations.
3. **Drift and geometric distortion.** [Winiarski et al., *Correction of
   artefacts associated with large area EBSD*](https://doi.org/10.1016/j.ultramic.2021.113315)
   documents long-range drift and scan distortions in electron microscopy. This
   supports position, rotation, and scale variation across captures.
4. **Correlation plus learned discrimination.** [Buniatyan et al., *Deep
   Learning Improves Template Matching by Normalized Cross
   Correlation*](https://arxiv.org/abs/1705.08593) motivates learning a score
   that separates true from false NCC matches. This supports the hard-negative
   re-ranking stage.

## Parameter-to-reference map

| Generator choice | Current range | Rationale |
|---|---:|---|
| Reference/search Gaussian noise | 3 / 7 intensity sigma | 1 |
| Reference/search multiplicative noise | 2.5% / 7.5% | 1 |
| Gaussian blur | 0–1.05 px | 2 |
| Rotation | ±2° target; ±3° re-ranker scan | 2, 3 |
| Scale | 0.94–1.06 target; 0.09–0.125 default search-ratio scan | 2, 3 |
| Edge brightening | 0.65–0.72 factor | 1 |

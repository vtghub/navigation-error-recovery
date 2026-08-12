# Drift-Sense diagrams

These diagrams are living artifacts. Update their `Updated` line and affected
nodes after every implementation phase.

Updated: 2026-08-12 — all phases complete; release v0.1.0 is synchronized

## Architecture diagram

```mermaid
flowchart LR
  subgraph Data["Synthetic data protocol"]
    G["Generator\nDRAM / FinFET"] --> M["metadata.json\ntruth + degradation"]
    G --> R["Reference image"]
    G --> S["Search image"]
  end
  subgraph Runtime["Evaluator-facing runtime"]
    R --> C["Multi-scale NCC\ncoarse retrieval"]
    S --> C
    C --> L["Portable MLP reranker\ncurrent default"]
    C -. "opt-in five-angle retrieval\ncoverage diagnostic" .-> HD["Candidate-quality report\n93.3% coarse recall"]
    C -. "experimental candidates" .-> CNN["Siamese CNN\nmatch + offset heads"]
    L --> Q["Sub-pixel refinement\nseparation confidence"]
    CNN -. "not promoted" .-> Q
    Q --> XY["(x, y) coordinate"]
  end
  M --> B["Benchmark + stratification"]
  XY --> B
  B --> Cal["Held-out calibration\nescalate below threshold"]
  Cal --> Ev["Evidence manifest\n30 outputs + visuals"]
```

## Feature map diagram

```mermaid
flowchart TB
  Ref["Reference image"] --> Resize["10x scale hypotheses"]
  Search["Search image"] --> NCC["FFT normalized\ncross-correlation maps"]
  Resize --> NCC
  NCC --> Peaks["Separated periodic peaks\nscale + rotation candidate"]
  Peaks -. "coverage measurement" .-> Recall["Recall@10 / Recall@20\nrotation-aware option"]
  Peaks --> F1["Raw NCC"]
  Peaks --> F2["Gradient NCC"]
  Peaks --> F3["Contrast similarity"]
  Peaks --> F4["Edge-energy similarity"]
  Peaks --> F5["Rotation match"]
  F1 --> MLP["MLP candidate score"]
  F2 --> MLP
  F3 --> MLP
  F4 --> MLP
  F5 --> MLP
  MLP --> Pick["Best separated candidate\ncenter tie-break"]
  Pick --> Sub["Quadratic sub-pixel fit"]
```

## Request-flow diagram

```mermaid
sequenceDiagram
  participant E as Evaluator
  participant I as infer.py
  participant C as Coarse retrieval
  participant M as MLP reranker
  participant R as Peak refinement
  E->>I: reference path, search path, weights
  I->>C: build scale candidates and NCC maps
  C-->>I: top periodic candidates
  I->>M: extract candidate features and scores
  M-->>I: candidate ranking
  I->>R: refine selected NCC peak
  R-->>I: sub-pixel coordinate + separation confidence
  I-->>E: single (x, y) output
  Note over I: Offline calibration may flag low confidence for review;
  Note over I: evaluator output remains one coordinate.
```

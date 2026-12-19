# VRU Safety Layer Demo Report

Synthetic scenario across 5 fixed seeds ([0, 1, 2, 3, 4]), 120 steps/seed, dt=1.0s.

| Metric | Adaptive (mean ± std) | Fixed Baseline (mean ± std) |
|---|---:|---:|
| Near-miss count (de-duplicated) | 4.0 ± 0.0 | 4.0 ± 0.0 |
| Pedestrian clearance violations | 5.4 ± 5.39 | 11.0 ± 0.0 |
| Mean pedestrian wait (s) | 0.7 ± 0.25 | 0.0 ± 0.0 |
| Safety interventions triggered | 7.8 ± 0.98 | 0.0 ± 0.0 |

# Changelog

## 0.1.0 (unreleased)
- UF dataset loader for the six formats of the UCLA archive; download with MD5 check.
- Cycle segmentation and per-cycle table with temperature-corrected resistance index.
- Module-level cycles for skids that backwash modules in rotation; Darcy resistance in m⁻¹.
- Leakage-free supervised framing, walk-forward splitter, baselines, regime forecaster.
- Diebold-Mariano test (HLN correction), k selection and cluster stability.
- Local and Spark backends for the map (run -> cycles) and reduce (regime -> model) steps,
  with identical results; scaling benchmark.

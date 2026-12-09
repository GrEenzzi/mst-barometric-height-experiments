# Limitations

Phase 0 creates infrastructure, not scientific evidence. In particular:

- no real ADVIO or PerfLoc file has been inspected;
- dataset fields, units, clocks, coordinate frames, run grouping, and licenses
  remain unverified;
- no processed sequence, split, baseline, model, metric, or figure exists;
- ADVIO continuous reference trajectories may share information with VIO and are
  not assumed to be fully independent external truth;
- no manually verified ADVIO motion-mode annotation exists;
- PerfLoc paired devices may observe the same motion, so paired-device results do
  not establish unseen-route generalization;
- summing predicted event variances initially assumes an independence
  approximation and ignores temporal covariance; this must be stated and tested;
- pressure-derived height remains sensitive to weather, HVAC effects, device
  calibration, latency, and clock alignment;
- a future improvement must not be claimed from overlapping-window statistics.

These limitations are updated when each audit or experiment produces evidence.

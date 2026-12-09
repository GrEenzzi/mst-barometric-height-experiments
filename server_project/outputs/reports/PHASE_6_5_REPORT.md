# Phase 6.5 Report

Decision summary:

- IMU criterion A: **not satisfied** (real beats zero on multi-horizon RMSE in 2/5 folds and on accumulated drift in 2/5 folds).
- GRU criterion B: **not satisfied** (Full beats Independent-event on multi-horizon RMSE in 2/5 folds, H=8 in 2/5, 16 s in 1/5, and accumulated drift in 1/5).
- Phase 7 primary mean backbone: **Barometer MLP**.
- Keep Independent-event as the main learned baseline and Full TCN+GRU as an auxiliary comparison.
- Continue to compare multiple backbones if Phase 7 is authorized.

All results use five frozen ADVIO folds with one seed per fold and are not final paper results. All 35 new runs completed, the final test suite passed 112 tests, and Phase 7 was not started. The complete report is stored at repository root as `PHASE_6_5_REPORT.md`.

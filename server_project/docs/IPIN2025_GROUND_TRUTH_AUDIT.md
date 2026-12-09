# IPIN 2025 Track 3: Vertical Ground-Truth Audit

## Official definition

The technical annex defines `POSI` as timestamp, latitude, longitude, **floor ID**, and building ID. Training `.tra` files contain point index, latitude, longitude, floor ID, and building ID. Scoring ground-truth CSV files likewise contain timestamp, longitude, latitude, floor ID, and point ID.

No official source in the package supplies continuous metric z, timestamped metric elevation, numeric floor elevations, or a floor-to-height conversion. Calibration `.cal` files contain map name, floor number, building number, map center, rotation, and planar meters-per-pixel only.

The competition's 15 m value is an evaluation penalty for a floor classification error. It is **not a physical floor height** and is never used as one here. Indoor GNSS altitude is a phone estimate, not the official vertical ground truth.

## Gate consequence

- Categorical floor references observed: 996
- Independent collection runs with at least one floor-ID change: 16
- Valid non-overlapping metric-height intervals: **0**
- Metric vertical reference available: **No**
- Eligibility: **Not Eligible**

Consequently, no meter-valued MAE/RMSE, model inference, canonical conversion, or sampling-rate theory evaluation is allowed for this dataset under Phase 11.5.

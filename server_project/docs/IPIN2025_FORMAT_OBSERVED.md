# IPIN 2025 Track 3: Observed Format

## Provenance

- Official record: https://zenodo.org/records/17087349
- DOI: `10.5281/zenodo.17087349`
- License: CC BY 4.0 (Zenodo metadata)
- Archive MD5: `e2d7c6101e9565d857abf228d52c93f4`
- Official parser: `ReadLogFile2025_tables.m`
- Official technical annex: `IPIN2025_-_track_3_technical_annex_v2.pdf`

## Observed package

The verified archive contains training, testing, and scoring text logs, the official Matlab parser, map-calibration files, categorical floor trajectories, scoring ground truth, evaluation scripts, and the technical annex. The audit found 76 sensor logfiles.

Each sensor row starts with a four-character tag. `PRES` is defined by both the official parser and annex as:

`PRES;AppTimestamp(s);SensorTimestamp(s);Pres(mbar);Accuracy(integer)`

Both raw timestamps and pressure values are retained. The SI rule is `Pa = mbar * 100`. No pressure resampling, interpolation, filtering, or repair was performed. Observed logfile-level median pressure rates span 5.49451-25 Hz (median 15.2624 Hz).

The common application timestamp is suitable for relating `POSI` events to pressure within a device logfile. Sensor timestamp provides native sampling intervals. Cross-device clocks are not forced into alignment.

Phones named in official material are Samsung A5 2017 (`SM-A520F`, SA52) and Samsung S24 Ultra 5G (`SM-S928B`, SG24). Paired training logfiles share `collection_run_id` by trial and session.

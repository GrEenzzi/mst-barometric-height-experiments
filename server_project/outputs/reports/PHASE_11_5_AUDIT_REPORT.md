# Phase 11.5 Stage A Audit Report

## Verdict: Not Eligible

IPIN 2025 Track 3 is **Not Eligible** for the requested third-dataset metric-height replication. It provides verified native pressure events and compatible categorical floor references, but no trustworthy meter-valued vertical reference. The preregistered stop condition therefore applies.

## Integrity and provenance

- Official Zenodo record: https://zenodo.org/records/17087349
- DOI: `10.5281/zenodo.17087349`
- License: CC BY 4.0
- Archive size: 148299059 bytes
- MD5: `e2d7c6101e9565d857abf228d52c93f4` (matches official)
- SHA-256: `120049c79f0e75bb8de5cb01ce50e299b7b0c29e5b75bad7d88655bd167f2d77`
- Extracted files: 155
- Sensor logfiles: 76
- Devices/models: SM-A520F, SM-S928B, from-log-header
- Two organizer-sorted testing/scoring logs omit phone headers; their device model remains explicitly unknown rather than inferred

The ZIP member list was fully checked for absolute paths, `..` traversal, and symlinks before extraction. The extracted raw tree is read-only. The archive remains preserved.

## Download recovery

- API metadata SHA-256: `f6d9c50c359e74f0770e446d415ab7133bafc7a3d8010aba40436c3d244c44ad`
- API link field observed: `self`
- Content URL: `https://zenodo.org/api/records/17087349/files/2025_IPIN_Competition_Track03.zip/content`
- Final HTTP status: `HTTP/1.1 200 OK`
- Content-Type: `application/octet-stream`
- Content-Length: `148299059`
- Response-header SHA-256: `4e7334a50496fefa3ee3d6aebc909aa88c1c2b50a708bbea950b1cd3e0a33f00`
- ZIP signature: `50 4b 03 04`
- ZIP CRC/path-safety tests: passed
- Invalid artifact retained: `/root/autodl-tmp/datasets/IPIN2025_Track3/2025_IPIN_Competition_Track03.zip`
- Invalid artifact size/MD5/SHA-256: `149577011` / `8eeb3a1cefc71f339ea00adb0ff83d17` / `bed567179833f5ee39ffdfb1ca31c365174cc0e33ece7d8a58bce3f1e609e755`
- Canonical official archive: `/root/autodl-tmp/datasets/IPIN2025_Track3/2025_IPIN_Competition_Track03.retry1.zip`


## Pressure and timebase

- All audited logfiles with pressure: 76/76
- Raw pressure unit: mbar, confirmed by official parser, annex, logfile headers, and observed range
- Conversion: `pressure_pa = pressure_mbar * 100`
- Median logfile event rate: 15.2624 Hz
- Logfile rate range: 5.49451-25 Hz
- Pressure sample range: 987.661-1024.38 mbar
- App timestamp is the common within-log clock; sensor timestamp retains native sampling intervals
- No resampling, interpolation, time correction, or cross-device alignment was performed

## Vertical reference

- Official floor-reference rows: 996
- Independent collection runs: 40
- Runs containing a floor-ID transition: 16
- Meter-valued vertical references: 0
- Valid non-overlapping metric intervals: 0

The 15 m competition floor penalty is not a floor height. No fixed floor height is assumed.

## Gate decision and stop

Failed criteria: `no_trustworthy_metric_vertical_reference, fewer_than_ten_metric_intervals`.

Stage B, canonical IPIN conversion, target-blind model correction audit, zero-shot inference, sampling-rate sweep, paper tables, and all model evaluation were **not run**. No IPIN label was used for fitting, checkpoint selection, normalizer fitting, calibration, or threshold choice. No other IPIN year was downloaded.

## Next candidate recommendation

The next dataset should expose raw timestamped barometer events plus official metric z/elevation or timestamped 3D anchors. A candidate must be audited before download or use; no substitute dataset was downloaded in this phase. A controlled self-collected multi-rate, multi-device vertical-motion dataset is the most direct way to guarantee both native event timestamps and meter-valued reference height.

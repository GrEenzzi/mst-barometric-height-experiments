# Processed Data Manifest

This is the deterministic Phase 3 canonical-data manifest. Machine-
specific paths remain in the ignored path configuration and output CSVs.
No model, pseudo-label, final split, pressure resampling, or Phase 4
artifact is included.

## Summary

- Processing code commit: recorded in every sequence metadata file and
  the ignored processed manifest
- ADVIO device sequences: 23
- PerfLoc AS4/AS5 device sequences: 10
- Canonical files: 186
- Total processed size: 155.25 MiB (162,790,311 bytes)
- Unique consumed raw-source size: 323.74 MiB (339,469,034 bytes)
- Processed/raw ratio: 0.480
- Compression: Parquet Zstandard; JSON metadata uncompressed
- Seed count: 0

## Table totals

| Table | Files | Rows | Size |
| --- | ---: | ---: | ---: |
| `anchor_intervals` | 10 | 84,120 | 1.35 MiB |
| `anchors` | 10 | 1,010 | 151.54 KiB |
| `barometer` | 31 | 116,980 | 4.42 MiB |
| `dense_reference` | 23 | 407,845 | 55.74 MiB |
| `events` | 23 | 121 | 250.87 KiB |
| `imu` | 33 | 1,707,225 | 59.97 MiB |
| `metadata` | 33 | 33 | 271.44 KiB |
| `vio` | 23 | 244,341 | 33.10 MiB |

## Authoritative machine-readable manifests

- `outputs/audits/processed_sequence_report.csv`
- `outputs/audits/processed_file_manifest.csv`
- `outputs/audits/processed_validation_report.csv`
- `outputs/audits/processed_manifest.json`

Every file row records its sequence, table, row/column count, byte
size, compression, and SHA-256. Every sequence metadata file records
the hashes of the raw files actually consumed.

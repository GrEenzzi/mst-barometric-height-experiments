# Phase 11.6 Candidate Ranking

Scores are descriptive only and never override hard gates.

| Rank | Candidate | Score / 100 | Hard gate | Main deficiency |
|---:|---|---:|---|---|
| 1 | `ipin2024_track4` | 62 | Metadata Insufficient | metric_vertical_reference |
| 2 | `ipin2023_track4` | 59 | Metadata Insufficient | metric_vertical_reference |
| 3 | `ipin2022_track4` | 54 | Not Eligible | metric_vertical_reference; no_trustworthy_metric_z |
| 4 | `ipin2021_track4` | 20 | Metadata Insufficient | pressure_unit_known; native_event_stream; metric_vertical_reference; timebase_compatible; reference_independence |
| 5 | `android_devices_2023` | 5 | Not Eligible | raw_pressure; metric_vertical_reference; no_trustworthy_metric_z |
| 6 | `android_uliss_2024` | 5 | Metadata Insufficient | raw_pressure_timestamp; pressure_unit_known; native_event_stream; metric_vertical_reference; timebase_compatible; reference_independence |
| 7 | `magnefi` | 0 | Not Eligible | metric_vertical_reference; reference_uses_pressure; no_trustworthy_metric_z |

The top score does not identify an eligible dataset: IPIN 2024 scores for raw pressure, timebase, runs, event-rate contrast and license, but fails the independent metric-z gate.

**Recommendation: No eligible public dataset found; proceed to controlled collection.**

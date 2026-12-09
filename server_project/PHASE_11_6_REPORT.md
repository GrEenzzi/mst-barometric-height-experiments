# Phase 11.6 Candidate Third-Dataset Eligibility Audit

Generated: 2026-08-03T11:54:37.986446+00:00

## Outcome

No candidate passed the Full, Limited, or Mechanism-Only hard gates. The unique recommendation is:

> **No eligible public dataset found; proceed to controlled collection**

This phase performed metadata and archive eligibility auditing only. No model was trained, loaded, fine-tuned, or run; no zero-shot inference or sampling-rate sweep was executed; Phase 12 was not started.

## Candidate comparison

| Candidate | Pressure + timestamp | Metric vertical reference | Independence | Timebase | Runs | Intervals | Decision |
|---|---|---|---|---|---:|---:|---|
| `ipin2024_track4` | Yes / Yes | Unverified nonconstant GT.h candidate; not accepted | probably_independent | Yes | 3 | 0 | **Metadata Insufficient** |
| `ipin2023_track4` | Yes / Yes | Unverified nonconstant GT.h candidate; not accepted | probably_independent | Yes | 2 | 0 | **Metadata Insufficient** |
| `ipin2022_track4` | Yes / Yes | No (floor ID only; KML z=0) | probably_independent | Yes | 2 | 0 | **Not Eligible** |
| `ipin2021_track4` | Yes / Yes | Unknown | unknown | Unknown | 0 | 0 | **Metadata Insufficient** |
| `android_uliss_2024` | Yes / Unknown | Unknown | unknown | Unknown | 0 | 0 | **Metadata Insufficient** |
| `android_devices_2023` | No / Unknown | No | unknown | Unknown | 0 | 0 | **Not Eligible** |
| `magnefi` | Unknown / Unknown | No timestamped independent z | not_independent | Unknown | 0 | 0 | **Not Eligible** |

The IPIN 2024 and 2023 MAT files contain a nonconstant `GT.h` candidate and share GPS Time-of-Week with pressure. However, official documentation does not identify the vertical reference source, its accuracy, or whether the evaluated pressure stream participated in generating it. Their KML altitude is zero, and the official evaluation metric uses horizontal distance plus a categorical floor penalty. Consequently `GT.h` is inventoried but not accepted as ground truth, leaving zero eligible metric intervals.

IPIN 2022 is more decisive: its official GT CSV contains time, longitude, latitude, categorical floor and point index only; GT KML altitude is zero. Its two cross-floor runs remain categorical and were not converted to metres.

## Required questions

1. **Raw pressure and timestamps:** confirmed in the three downloaded IPIN archives; metadata-only evidence exists for IPIN 2021; Android+ULISS 2024 and MagneFi claim barometer data but do not expose enough official package-level timestamp evidence; Android 2023 does not explicitly establish a barometer stream.
2. **Trustworthy metric vertical reference:** none of the seven candidates establishes a usable timestamped, pressure-independent metric z.
3. **Reference independence:** IPIN 2024/2023 only reach `probably_independent`; the vertical channel remains undocumented. IPIN 2022 has no metric z. MagneFi uses barometer to help validate floor change and offers only activity/floor-style vertical evidence.
4. **Timebase:** IPIN 2024/2023/2022 pressure and published reference records use GPS ToW and overlap. Other candidates remain unconfirmed. Time compatibility alone does not create a metric reference.
5. **Independent cross-floor runs:** IPIN 2024: 3; IPIN 2023: 2; IPIN 2022: 2 categorical runs on one path/day; other candidates: not established for eligibility.
6. **Non-overlapping metric intervals:** 0 for every candidate because no trustworthy independent metric z passed the gate.
7. **Native event rate:** downloaded IPIN logs preserve one timestamp per pressure event at roughly 50 Hz (observed P05–P95 about 49.998–50.000 Hz). Within-dataset rate is nearly fixed, but its rate strongly differs from ADVIO (~0.893 Hz), so rate-related mechanisms would be analyzable only if a valid reference existed.
8. **IPIN 2024:** `Metadata Insufficient`, not Full Eligible.
9. **IPIN 2023/2022 independence:** they are the same IPIN Track 4/ULISS family, not three independent external domains. They are different-year collections; 2022 explicitly shares the ULISS equipment family with 2021.
10. **Android+ULISS large download:** no. The 5.60 GB archive failed the metadata pre-gate because independent timestamped indoor metric z was not established.
11. **MagneFi:** the official paper was located and confirms barometer plus stairs data, but no formal official data-package link and no timestamped independent metric z were found. No unofficial mirror was used.
12. **Full Eligible dataset:** none.
13. **Limited Eligible dataset:** none; therefore no candidate should be added to the main text as descriptive external replication.
14. **Shared failure:** the common missing condition is a timestamped metric vertical reference whose source and independence from the evaluated pressure stream are documented.
15. **Search vs collection:** stop this bounded public-dataset search and move to controlled collection with surveyed/mocap/total-station/independent-reference z.
16. **External reproduction next:** no third-dataset model experiment is warranted from these candidates.

## Download and integrity record

Only IPIN 2024, 2023, and 2022 were fully downloaded, in priority order. All three matched the Zenodo API byte size and MD5, received an independently computed SHA-256, passed ZIP signature/CRC/path-traversal/symlink checks, and were extracted read-only. IPIN 2021 and both Android candidates were kept metadata-only; MagneFi remained official-source discovery-only.

The protected ADVIO+PerfLoc canonical signature matches the frozen Phase 11 value: `295af7e1971092e1650ad44f7eeff3db290638adb1d1abca85396ee13747166a` (186 files, 162790311 bytes). Protected tracked changes: `[]`. Repository `main.tex` present: `False`.

## Final recommendation

**No eligible public dataset found; proceed to controlled collection**

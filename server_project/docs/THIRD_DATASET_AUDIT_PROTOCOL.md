# Third-Dataset Audit Protocol

1. Fetch official metadata for every candidate before any archive download.
2. Rank candidates by the hard gates; the numerical score never overrides a
   failed gate.
3. Download only policy-authorized archives through the Zenodo Records API
   content link, without resume, into a fresh `.part` file.
4. Verify API size and checksum, compute SHA-256, check file signature, CRC,
   absolute/traversal paths, and symlinks before extraction.
5. Extract into an isolated read-only raw tree.
6. Inventory documentation, parsers, evaluation code, sensor logs, reference
   variables, coordinates, and timestamps without modifying source data.
7. Preserve raw pressure values and timestamps. SI conversion is audit-only.
8. Accept reference independence and time synchronization only from official
   evidence. Correlation, error minimization, model output, and visual shifting
   are forbidden alignment methods.
9. Build only adjacent or predefined non-overlapping reference intervals; never
   use all anchor pairs to inflate the sample count.
10. Stop after the first Full Eligible archive or after the bounded IPIN
    2024--2022 download allowance. No model or checkpoint is executed.

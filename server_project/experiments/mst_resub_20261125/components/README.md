# Component experiments for MST

Use the existing accuracy-upgrade project environment with PyTorch, NumPy, pandas, SciPy, PyYAML and PyArrow. The same checkout's `src/barofusion`, scripts, grouped split, frozen configuration, native sensor cache, dev and final caches, locked checkpoints and evaluated ADVIO predictions must be available. Fusion uses `data/processed/indexes/baro_events.parquet` and the corresponding ADVIO VIO tables. The runner never invokes the one-shot original final-run script.

Examples (all paths should point to the same archive and a new writable results directory):

```sh
python smoke_components.py --archive "$archive"
python run_components.py replay --archive "$archive" --output "$out" --fold 0 --processed-root "$processed"
python run_components.py train --archive "$archive" --output "$out" --fold 0 --seed 260730 --variant scale_only --device cuda
python run_components.py train --archive "$archive" --output "$out" --fold 0 --seed 260730 --variant drift_only --device cuda
python run_components.py evaluate --archive "$archive" --output "$out" --fold 0 --processed-root "$processed" --device cuda
python run_components.py summarize --archive "$archive" --output "$out"
```

Train each of the two head restrictions from scratch in folds 0–4, using seeds 260730, 20260731 and 314159 and the archived L0 objective, 90-epoch cap and patience 15. The original two-coordinate head preserves initialization, while the disabled branch's bound and contribution are zero during all training steps. Each training task is independently resumable. Run fold evaluation after the six refits for that fold and summarize after all five fold outputs exist. Replay runs independently of refits, compares fixed and full with anchor on/off and checks full anchor-on against the original locked H1 predictions and fusion ATE. The replay-only `--skip-fusion` option supports hosts lacking the original processed trajectories.

The evaluation holds beta, tau, bound and candidate fusion covariance fixed across learned conditions. The off condition removes the cumulative bound and keeps the local beta gain. This gives physics + beta*(raw−physics) for the frozen infinite tau. The fixed comparator uses its originally calibrated physics variance. No further training or calibration occurs for the archived full model. Archive/test access in this new reviewer-directed analysis is post hoc relative to the original study.

The local table reports 16-s sequence RMSE for the four original reporting views and per-sequence mean absolute difference between individual paired window predictions in each view and native. Overlapping local windows receive only the local gain and therefore match exactly for the full anchor-on/off contrast. The sequential table uses native H=1 increments and resets at index gaps. It retains every contiguous chain's signed and absolute terminal reference error, plus the maximum absolute cumulative deviation from the fixed comparator. The pooled terminal measure averages chain magnitudes within each sequence; excursion uses the worst chain in that sequence. The entire-sequence endpoint is only interpretable on continuous coverage. H1 segment endpoints differ from the original 16-s-chain validation selection metric. All sequences receive equal weight after averaging the three seed metrics. Fusion ATE uses the original solver and support (22 sequences); all local/chain metrics use the 23 outer sequences.

The summary includes every condition and metrics, paired differences relative to full anchor-on, and descriptive sequence-paired 95% bootstrap intervals (10,000 draws; seed 20261125; no multiplicity adjustment). For anchor-only effects compare the matched full/off and full/on conditions at fixed beta and covariance. Results are written under the new output root and the main summary appears only after all five fold files and their checksums have been validated.

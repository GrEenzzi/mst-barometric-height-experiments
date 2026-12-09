# Local evidence for the MST experiments

This directory supplements the archived server project. It preserves local analysis outputs, editable figure sources and independent verification records. All six final manuscript figure PDFs are in `paper_figures/published/`. No full manuscript, referee response, submission package, raw phone recording, remote access helper, credential or environment binary is included here.

## Manuscript figures

From this directory, run the following command with Python, NumPy, pandas, Matplotlib, XeLaTeX and the TeX Live standalone, TikZ and siunitx packages installed. Choose an output directory that does not exist.

```sh
python paper_figures/rebuild_figures.py --output rebuilt-figures
```

The driver executes the archived drawing code in a temporary copy. The two relevant figure functions in the historical reader-revision script also draw earlier supporting panels. The driver retains only the two panels that appeared in the final paper.

| Figure | Source and inputs |
|---|---|
| 1 | `fig1/figure1_ppn_affine_overview.py` is the final drawing code from the September protocol submission directory. The earlier editable design, which had a different figure number, is labelled separately. |
| 2a and 2b | `fig2/latex_paper/scripts/build_reader_revision_artifacts.py` is the original plotting module. The included phase 11.7 and 12C CSVs are all inputs to the two invoked functions. |
| 3 | `fig3/fig04_local_horizons.tex` was recovered from the original figure-specific edit records. Its filename preserves an earlier figure number. The associated locked CSV gives the per-horizon RMSE values. |
| 4 | `fig4/fig04_sampling_view_stability.tex` was recovered from the original figure-specific edit records. The locked table records the native and retained-view estimates used for the plot. |
| 5 | `fig5/experiments/mst_resub_20261125/orchestration/paired_diagnostics.py` reads the three archived accuracy-upgrade inputs in the neighbouring experiment directory. The frozen pair table and summary are included. The local-height comparison uses 23 complete sequences and the fusion comparison uses 22. |

All six original PDFs are byte copies from the 8 December caption revision. The Fig. 1 PDF also matches its September archive. The two Fig. 2 PDFs match the v7.3 package, and Fig. 5 matches the November experiment output. Following fresh generation, all six matched the final figures pixel for pixel when rendered with Poppler at 144 dpi. Details and hashes are in `paper_figures/render_verification.json`. Matplotlib 3.11.1 reproduced all six rasters and Matplotlib 3.11.2 separately reproduced Fig. 1. Earlier Matplotlib versions can render differently.

## Conditional uncertainty analysis

`experiments/gum_uncertainty/` contains the complete local experiment folder, excluding interpreter caches. It contains original Python scripts, the locked protocol and checksums, the convergence amendment, the pressure and IMU parameter estimates, the Monte Carlo outputs, sensitivity summaries, three window-level Parquet files and the original analysis and claim audits. The protocol and amendment were checked against their original SHA-256 records. The analysis quantifies conditional propagation of characterized input variations through frozen estimators. It does not quantify all possible sources of uncertainty.

The code preserves its original relative paths. For full re-execution, work on a separate copy. In the working project, place the experiment at `experiments/gum_uncertainty/` and make the restored accuracy-upgrade directory available as `.accuracy_upgrade_edit/experiments/accuracy_upgrade/`. For example, a symlink named `.accuracy_upgrade_edit` at that working project root may point to a separate restored server-project root containing `experiments/accuracy_upgrade/`. Required inputs include the fold windows and features, selected checkpoints, splits and the 23 per-sequence ADVIO sensor caches. The latter must come from the original authorized archive or be regenerated from the ADVIO source data using the upstream preprocessing code. `gum_upstream_inputs.tsv` records the local input paths and SHA-256 hashes. Per-sequence sensor arrays are omitted here. The original local environment contained Python 3.13, PyTorch 2.13.0, NumPy 2.5.2, pandas 3.0.5, PyArrow 25.0.1, SciPy 1.18.0 and PyYAML 6.0.3. Raw-sensor Monte Carlo propagation and training were not rerun when making this backup.

## Selection records and local replay checks

`selection_evidence/` preserves the September protocol audit's `evidence_sources/` directory, including the predeclared plan, fold split, frozen config, ranking tables, 15 fold-by-loss records for the focused second round, and archived source snapshots. `archived_train_window_low_memory_version.py` retains its historical name. The server project's active experiment supplies the runnable upstream code.

`local_verification/` preserves selected independent checks from the 6 December native-only CNN, temporal PPN and original CNN result archives. The native-only CNN table replay succeeded. The separate CPU prediction replay exceeded its original 0.02 mm pointwise tolerance (maximum difference 0.603 mm). The independent GPU replay matched all 19,542 predictions exactly. The temporal PPN check recomputed the paired statistics over complete sequences. For the original CNN, `local-audit/` contains the earlier diagnostic, while `primary-seal-audit/` and `local-score/` refer to the final sealed blind predictions. Keep those checks distinct. The full model bundles, full server logs and duplicate score tables remain with their experiment directories in the main backup.

`SHA256SUMS.txt` covers every file in this supplement except itself. Historical experiment scripts are provided unchanged. The figure rebuild driver, verification metadata, upstream input index, this provenance file and the supplement-wide checksum list were added for this backup.

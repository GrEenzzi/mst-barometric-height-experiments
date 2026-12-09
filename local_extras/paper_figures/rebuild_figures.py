#!/usr/bin/env python3
"""Render the six manuscript figure assets from the archived drawing sources."""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output", required=True, type=Path, help="new directory for the six PDFs")
    out = ap.parse_args().output.resolve()
    if out.exists():
        ap.error("Please choose a new output directory to preserve existing PDFs.")
    here = Path(__file__).resolve().parent
    with tempfile.TemporaryDirectory(prefix="mst-figure-render-") as tmp:
        work = Path(tmp)
        for sub in ("fig1", "fig2", "fig3", "fig4", "fig5"):
            shutil.copytree(here/sub, work/sub)
        env = {**os.environ, "MPLBACKEND": "Agg", "MPLCONFIGDIR": str(work/"mpl"),
               "PYTHONDONTWRITEBYTECODE": "1"}
        def run(argv, cwd):
            subprocess.run(argv, cwd=cwd, env=env, check=True)
        run([sys.executable, "figure1_ppn_affine_overview.py"], work/"fig1")
        fig2 = work/"fig2"; stage2 = fig2/"measurement_submission_v7_3"
        (fig2/"latex_paper/figures_reader_revision").mkdir()
        stage2.mkdir()
        run([sys.executable, "-c",
             "import build_reader_revision_artifacts as f; f.set_style(); "
             "f.figure2_initial_rate_transfer(); f.figure3_matched_interaction()"],
            fig2/"latex_paper/scripts")
        for sub,stem in (("fig3","fig04_local_horizons"),("fig4","fig04_sampling_view_stability")):
            run(["xelatex", "-interaction=batchmode", "-halt-on-error",stem+".tex"], work/sub)
        run([sys.executable,"paired_diagnostics.py"],work/"fig5/experiments/mst_resub_20261125/orchestration")
        src = {
            "figure1_ppn_affine_overview.pdf": work/"fig1/figure1_ppn_affine_overview.pdf",
            "fig02a_initial_rate_heatmap.pdf": stage2/"fig02a_initial_rate_heatmap.pdf",
            "fig02b_matched_ablation.pdf": stage2/"fig02b_matched_ablation.pdf",
            "fig03_local_horizons.pdf": work/"fig3/fig04_local_horizons.pdf",
            "fig04_sampling_view_stability.pdf": work/"fig4/fig04_sampling_view_stability.pdf",
            "fig05_sequence_pairs.pdf": work/"fig5/experiments/mst_resub_20261125/results/paired_diagnostics/sequence_pairs.pdf",
        }
        out.mkdir(parents=True)
        for name,path in src.items():
            shutil.copyfile(path,out/name)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Check selected 2026-12-08 MST results. Read-only, Python 3.8+, no dependencies.

Run: python3 check_paper_values.py /path/to/restored
The directory contains server_project/ and local_extras/. Alternate roots can be
given with --server-project and --local-extras. This checks reported statistics
from saved CSV records. It does not replay checkpoints or raw sensor processing.
"""
import argparse
import csv
import math
import sys
from pathlib import Path
from statistics import mean

SEEDS = ("260730", "20260731", "314159")
IDS = {"advio-%02d" % i for i in range(1, 24)}


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise ValueError("Empty table: " + str(path.name))
    return rows


def select(rows, **keys):
    return [r for r in rows if all(r[k] == v for k, v in keys.items())]


def one(rows, **keys):
    chosen = select(rows, **keys)
    if len(chosen) != 1:
        raise ValueError("Expected one record for %r, found %d" % (keys, len(chosen)))
    return chosen[0]


def require(test, message):
    if not test:
        raise ValueError(message)


def near(actual, target, digits=4):
    # One half of the last printed unit, plus a small floating-point allowance.
    x = float(actual)
    require(math.isfinite(x) and abs(x-target) <= 0.5 * 10**(-digits) + 1e-12,
            "Expected %.*f, observed %.12g" % (digits, target, x))


def seqs(rows, nkey=None, expected=IDS):
    require(len(rows) == len(expected) and {r["sequence_id"] for r in rows} == expected,
            "Sequence rows missing, duplicated, or unexpected")
    if nkey:
        require(sum(int(r[nkey]) for r in rows) == 3257, "Expected 3,257 physical windows")


def avg(rows, column):
    return mean(float(r[column]) for r in rows)


def run(server, extra):
    exp = server / "experiments"
    base = exp / "accuracy_upgrade"
    resub = exp / "mst_resub_20261125" / "results"
    def mechanism():
        data = read(server / "outputs/phase12c/metrics/factorial_main_effects.csv")
        for direction, target in (("native_train", .3514), ("0p5_train", -.5133)):
            r = one(data, direction=direction, seed_scope="pooled_seed_mean",
                    effect="time_scaling_unbounded_effect")
            near(r["estimate"], target)
            require(int(r["cluster_count"]) == 23 and int(r["repetitions"]) == 20000, "Factorial bootstrap size")
    def original():
        h = select(read(base / "accuracy_upgrade_per_sequence.csv"),
                   seed="three_seed_mean_metric", sampling_view="native")
        for t, ppn, fixed in zip(("2s", "4s", "8s", "16s"), (.1705,.2516,.3145,.3741),
                                  (.1777,.2708,.3553,.4219)):
            g = select(h, horizon=t)
            seqs(g)
            near(avg(g, "rmse_m"), ppn)
            near(avg(g, "physics_rmse_m"), fixed)
        s = read(base / "results/final_locked/rate_robustness.csv")
        for view, mm in (("causal_0p5hz",.21), ("causal_0p25hz",.70), ("random_thinning",1.42)):
            r = one(s, source_view="native", target_view=view)
            near(r["source_rmse_m"], .3706)
            near(1000 * (float(r["target_rmse_m"]) - float(r["source_rmse_m"])), mm, 2)
    def standard():
        g = read(resub / "cnn/results/paired_by_sequence.csv")
        seqs(g)
        for k, v in (("fair_cnn_rmse_m",.3577),("original_cnn_rmse_m",.4267),("ppn_rmse_m",.3741)):
            near(avg(g,k),v)
    def invariance():
        g = select(read(exp / "mst_original_cnn_holdout_20261206/score/paired_per_sequence.csv"), aggregation="seed")
        require(len(g) == 69, "Expected three seeds by 23 sequences")
        for seed in SEEDS:
            seqs(select(g,seed=seed),"n_pairs")
        require(all(int(r["exact_equal_pairs"]) == int(r["n_pairs"]) and float(r["max_abs_shift_m"]) == 0
                    for r in g), "Different native / thinned predictions in original CNN")
        near(avg(g,"native_rmse_m"), .4267)
        near(avg(g,"withheld_0p75_rmse_m"), .4267)
    def withheld(path, prefix, shift, expected, ppn=False):
        rows = read(path / "paired_per_sequence.csv")
        if ppn:
            rows = select(rows, analysis="unit_gain")
        # Each sequence occurs once per seed. Weight seeds and sequences equally.
        g = []
        for seed in SEEDS:
            part = select(rows, estimand="seed_"+seed)
            seqs(part, "n_windows")
            g.extend(part)
        ens = select(rows, estimand="ensemble")
        seqs(ens, "n_windows")
        for data, values in ((g, expected[:3]), (ens, expected[3:])):
            near(avg(data,prefix+"native_rmse_m"), values[0])
            near(avg(data,prefix+"unseen_rmse_m"), values[1])
            near(1000*avg(data,shift), values[2], 1)
    def augmented():
        # Read the fit's own two published summaries. Check per-sequence rows
        # independently via the matched CNN columns in the temporal comparison.
        data = read(exp / "mst_cnn_holdout_20261206/work/results/paired_summary.csv")
        for label, nr, tr, shift in (("mean_of_seed_metrics",.3546,.3532,15.8),("ensemble",.3507,.3494,11.6)):
            r = one(data,estimand=label)
            require(int(r["n_sequences"]) == 23 and int(r["n_windows"]) == 3257, "CNN sample counts")
            near(r["cnn_native_rmse_m"],nr)
            near(r["cnn_unseen_rmse_m"],tr)
            near(1000*float(r["cnn_paired_prediction_mae_m"]),shift,1)
        withheld(exp / "mst_ppn_gru_holdout_20261206/work/results","cnn_","cnn_paired_prediction_mae_m",
                 (.3546,.3532,15.8,.3507,.3494,11.6))
    def component_fusion():
        comp = read(resub / "components/summary/condition_means.csv")
        for tag, rmse, end, dev in (("full_anchor",.3741,.7600,.4688),("full_no_anchor",.3741,1.0571,.9932),
                                    ("scale_only",.4084,.6895,.3047),("drift_only",.3682,.8352,.4702)):
            r = one(comp, variant=tag)
            for col, val in (("rmse16_native_m",rmse),("mean_segment_terminal_abs_error_m",end),("max_contiguous_abs_deviation_m",dev)):
                near(r[col], val)
        all_rows = read(resub / "paired_diagnostics/sequence_pairs.csv")
        seqs(all_rows)
        rows = [r for r in all_rows if r["ppn_ate_m"]]
        seqs(rows, expected=IDS-{"advio-23"})
        for col, v in (("ppn_ate_m",.8025),("fixed_ate_m",.7763),("vio_only_ate_m",1.1567)):
            near(avg(rows,col),v)
    def transfer():
        rows = select(read(base / "accuracy_upgrade_per_run.csv"), sampling_view="native")
        counts = {"as4-2017101603":91,"as4-2017111601":273,"as5-2017111702":18,"as5-2017111703":6}
        require(len(rows) == 4, "Expected four PerfLoc runs")
        pooled = one(read(base / "results/final_locked/perfloc_summary.csv"), sampling_view="native")
        require(int(pooled["unit_count"]) == 4, "PerfLoc unit count")
        near(pooled["pooled_mae_m"], .2647)
        near(pooled["physics_pooled_mae_m"], .2679)
        byrun = read(exp / "tian2026_cnn_bilstm_cross_dataset/results/perfloc_run_results.csv")
        for k, n in counts.items():
            anchor = one(byrun, run_id="perfloc-additional-"+k, method="Fixed hypsometric")
            require(int(anchor["n"]) == n, "Unexpected interval count in "+k)
        cnn_runs = [r for r in select(byrun, method="Tian2026-CNNBiLSTM-CF") if "-as4-" in r["run_id"]]
        require(len(cnn_runs) == 2, "Expected two AS4 CNN runs")
        near(avg(cnn_runs,"mae_m"), .2373)
        for col, goals in (("mae_m",(.2208,.4622,.3415,.2647)),("physics_mae_m",(.2317,.2898,.2608,.2679))):
            vals = [float(one(rows,collection_run_id="perfloc-additional-"+k)[col]) for k in counts]
            for actual, goal in zip((mean(vals[:2]),mean(vals[2:]),mean(vals),sum(v*n for v,n in zip(vals,counts.values()))/388),goals):
                near(actual,goal)
    def gum():
        d = extra / "experiments/gum_uncertainty"
        rows = read(d / "uncertainty_horizon_summary.csv")
        for seconds, n, fixed, ppn in ((2,3556,.1142,.0990),(4,3510,.1524,.1210),(8,3418,.1934,.1417),(16,3257,.2241,.1524)):
            for model,src,val in (("Fixed hypsometric","pressure characterized",fixed),("PPN-Affine three-checkpoint ensemble","all_included",ppn)):
                r = one(rows,horizon_s="%.1f" % seconds,estimator=model,source=src)
                require(int(r["instances"]) == n, "GUM sample size")
                near(r["median_u_in_m"],val)
        g = select(read(d / "mc_convergence.csv"), source="all_included", comparison="extended_20k_to_50k")
        require(len(g) == len({r["window_id"] for r in g}) == 60 and
                all(0 <= float(r["u_rel_change"]) <= .02 for r in g), "GUM convergence")
    jobs = [
        ("Fig 2b, factorial rate-minus-direct contrasts", mechanism),
        ("Figs 3-4, native sequence means and original ensemble stability", original),
        ("Table 5, standard native fits", standard),
        ("Table S8, original CNN invariance in 9,771 pairs", invariance),
        ("Table S5, four-view scalar PPN", lambda: withheld(resub / "unseen","","paired_prediction_mae_m",
                                                        (.3787,.3858,59.3,.3736,.3786,53.0),ppn=True)),
        ("Table S7, four-view augmented CNN", augmented),
        ("Table S8, native-only CNN with 34 features", lambda: withheld(exp / "mst_cnn_nativeonly_20261206/work/results",
                                "b_","b_shift_m",(.3486,.3505,18.6,.3452,.3469,17.6))),
        ("Table S9, temporal PPN", lambda: withheld(exp / "mst_ppn_gru_holdout_20261206/work/results",
                                "gru_","gru_paired_prediction_mae_m",(.3759,.3787,47.1,.3648,.3652,39.8))),
        ("Table 7 and Fig 5, component and fusion errors", component_fusion),
        ("Table S6, PerfLoc run and interval weighting", transfer),
        ("Table 6, propagated uncertainty and convergence", gum),
    ]
    failed = 0
    for label, job in jobs:
        try:
            job()
        except (OSError, csv.Error, KeyError, ValueError, ArithmeticError) as exc:
            print("FAIL  %s | %s" % (label, exc), file=sys.stderr)
            failed += 1
        else:
            print("PASS  " + label)
    print("%d/%d result groups passed." % (len(jobs)-failed,len(jobs)))
    return bool(failed)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("restored", type=Path, nargs="?", default=Path("."))
    ap.add_argument("--server-project", type=Path)
    ap.add_argument("--local-extras", type=Path)
    args = ap.parse_args()
    sys.exit(run(args.server_project or args.restored / "server_project",
                 args.local_extras or args.restored / "local_extras"))

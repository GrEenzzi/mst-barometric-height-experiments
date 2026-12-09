#!/usr/bin/env python3
"""Independent scoring of sealed native/withheld-rule original-CNN predictions. No training or inference."""
import argparse, hashlib, json, os, platform, sys
from pathlib import Path
from datetime import datetime, timezone

import numpy as np
import pandas as pd

ORIGINAL_SHA = "3cf32bfe7287a79b01eb494b5ac46bd5d138d3f59d83b036d787308dd13d67fd"
PAIRED_SHA = "56d9dac50377f3cd0e03ab89cb1e7c6d92cb869addab2a0d7921661f435e0fe1"
SEEDS=(260730,20260731,314159)
TEST_FOLDS = [ [1,5,15,22],[4,6,14,20],[2,7,12,13,21],[3,8,11,16,18],[9,10,17,19,23] ]
NWIN=3257
K=["fold","sequence_id","window_id","seed"]
I=K[:-1]
SHARED=["window_start","window_end","delta_h_physics","start_source_event_index","end_source_event_index",
        "duration","events_native","events_unseen"]
O=["a_native_m","a_unseen_m"]
def check(cond,msg):
    if not cond: raise RuntimeError(msg)
def sha(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda:f.read(1048576),b""):h.update(b)
    return h.hexdigest()
def inv(f):
    check(f[K].notna().all().all(),"Null key")
    check(not f.duplicated(K).any(),"Duplicate seed/window key")
    f=f.set_index(K).sort_index()
    check(len(f)==3*NWIN,"Missing/extra seed/windows")
    return f
def rmse(x,y):
    return float(np.sqrt(np.mean(np.square(x-y))))
def metrics(g):
    r,n,u,o=(g[c].to_numpy(dtype=np.float64) for c in ["reference_m",*O,"historical_native_m"])
    d=np.abs(u-n)
    return dict(native_rmse_m=rmse(n,r), withheld_0p75_rmse_m=rmse(u,r), paired_rmse_change_m=rmse(u,r)-rmse(n,r),
                mean_abs_shift_m=float(d.mean()), max_abs_shift_m=float(d.max()), exact_equal_pairs=int(np.sum(n==u)),
                n_pairs=len(g),native_minus_historical_rmse_m=rmse(n,r)-rmse(o,r),max_abs_native_vs_historical_m=float(np.max(np.abs(n-o))))
def aggregate(records):
    df=pd.DataFrame(records)
    out={}
    for k in ["native_rmse_m","withheld_0p75_rmse_m","paired_rmse_change_m","mean_abs_shift_m","native_minus_historical_rmse_m"]:
        out[k]=float(df[k].mean())
    for k in ["max_abs_shift_m","max_abs_native_vs_historical_m"]:out[k]=float(df[k].max())
    for k in ["exact_equal_pairs","n_pairs"]:out[k]=int(df[k].sum())
    return out
def main():
    p=argparse.ArgumentParser(description=__doc__)
    for n in ["blind","original","paired","out"]:p.add_argument("--"+n,required=True,type=Path)
    a=p.parse_args()
    for x,h in [(a.original,ORIGINAL_SHA),(a.paired,PAIRED_SHA)]:check(sha(x)==h,f"Unrecognized frozen archive: {x}")
    blind_hash=sha(a.blind)
    b=pd.read_parquet(a.blind)
    check(not any('reference' in c.lower() or 'label' in c.lower() for c in b),"Reference or label in blind output")
    n=inv(b[K+SHARED+O]);oldcsv=inv(pd.read_csv(a.original,float_precision="round_trip"))
    oldp=inv(pd.read_parquet(a.paired,columns=K+SHARED+["a_native_m","reference_m"]))
    check(n.index.equals(oldcsv.index) and n.index.equals(oldp.index),"Test role, seeds, window grid or window order differ after keyed alignment")
    for c in SHARED:
        check(np.array_equal(n[c],oldp[c]),"Physical key/pressure-event mismatch against independently retained view: "+c)
    for c,src in [("window_start","window_start"),("window_end","window_end"),("delta_h_physics","delta_h_physics"),
                  ("reference_m","delta_h_reference"),("a_native_m","baseline_prediction_m")]:
        check(np.array_equal(oldp[c],oldcsv[src]),"Native reference archives disagree: "+c)
    x=n.reset_index().copy()
    x["historical_native_m"]=oldcsv.baseline_prediction_m.to_numpy(np.float64)
    x["reference_m"]=oldcsv.delta_h_reference.to_numpy(np.float64)
    check(np.isfinite(x.select_dtypes("number").to_numpy()).all(),"Nonfinite records")
    check(set(x.seed)==set(SEEDS),"Unexpected seed")
    check(x.groupby(I).size().eq(3).all() and x.window_id.nunique()==NWIN,"Physical windows incomplete")
    check(x.groupby("seed").window_id.nunique().eq(NWIN).all(),"Seed windows incomplete")
    check(x.groupby("window_id")[SHARED+["reference_m"]].nunique().eq(1).all().all(),"Window invariants differ across seeds")
    for fold,ids in enumerate(TEST_FOLDS):
        want={f"advio-{i:02d}" for i in ids}
        for seed in SEEDS:check(set(x.loc[(x.fold==fold)&(x.seed==seed),"sequence_id"])==want,"Incorrect frozen test assignments")
    check(np.all(x.events_native>=x.events_unseen) and np.all(x.events_unseen>=2) and (x.events_native>x.events_unseen).any(),"Invalid or trivial thinning")
    check(np.all(x.end_source_event_index>x.start_source_event_index),"Invalid source indices")
    # Frozen-model replay across GPU/software may differ by floating-point round-off.
    # This check compares against the archived original prediction, not between the new views.
    max_replay=float(np.max(np.abs(x.a_native_m-x.historical_native_m)))
    check(max_replay<=2e-5,f"Historical native prediction replay discrepancy > 20 micrometres: {max_replay}")
    rows=[];details=[];seed_results=[]
    for seed in SEEDS:
        xs=x.loc[x.seed.eq(seed)]
        rec=[]
        for (fold,seq),g in xs.groupby(["fold","sequence_id"]):
            m=metrics(g);rec.append(m);details.append(dict(aggregation="seed",seed=str(seed),fold=fold,sequence_id=seq,**m))
        gm=aggregate(rec);seed_results.append(gm);rows.append(dict(aggregation="seed",seed=str(seed),n_sequences=23,**gm))
    meanrow=aggregate(seed_results);rows.append(dict(aggregation="mean_of_seed_metrics",seed="all",n_sequences=23,**meanrow))
    # Compute the ensemble in float64, retaining the full precision of the stored predictions.
    ens=x.groupby(I,sort=True)[["reference_m",*O,"historical_native_m"]].mean(numeric_only=True).reset_index()
    for c in O: # numpy float64 mean of raw predictions (avoid pandas aggregating float32 in-place)
        ens[c]=x.assign(**{c:x[c].astype("float64")}).groupby(I,sort=True)[c].mean().to_numpy()
    rec=[]
    for (fold,seq),g in ens.groupby(["fold","sequence_id"]):
        m=metrics(g);rec.append(m);details.append(dict(aggregation="ensemble",seed="all",fold=fold,sequence_id=seq,**m))
    ensemble=aggregate(rec);rows.append(dict(aggregation="ensemble",seed="all",n_sequences=23,**ensemble))
    for (fold,seq),sub in pd.DataFrame(details).query("aggregation=='seed'").groupby(["fold","sequence_id"]):
        m=aggregate(sub.to_dict("records"));details.append(dict(aggregation="mean_of_seed_metrics",seed="all",fold=fold,sequence_id=seq,**m))
    check(abs(meanrow["native_rmse_m"]-0.42667936094650394)<2e-5,"Native sequence-macro benchmark not reproduced")
    win=x[x.seed==SEEDS[0]];arr=np.abs(x[O[1]].to_numpy(np.float64)-x[O[0]].to_numpy(np.float64))
    f0=x[O[0]].to_numpy();f1=x[O[1]].to_numpy()
    a.out.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(rows).to_csv(a.out/"paired_summary.csv",index=False,float_format="%.16g")
    pd.DataFrame(details).to_csv(a.out/"paired_per_sequence.csv",index=False,float_format="%.16g")
    x.sort_values(K).to_parquet(a.out/"scored_windows.parquet",index=False)
    summary={"verified":True,"created_utc":datetime.now(timezone.utc).isoformat(),"python":platform.python_version(),"numpy":np.__version__,"pandas":pd.__version__,
       "script_sha256":sha(Path(__file__)),"inputs_sha256":{"blind":blind_hash,"original_csv":ORIGINAL_SHA,"prior_scored_parquet":PAIRED_SHA},
       "n_sequences":x.sequence_id.nunique(),"total_physical_windows":NWIN,"seeds":list(SEEDS),"n_fold_seed_cells":x[["fold","seed"]].drop_duplicates().shape[0],"n_pairs":len(x),
       "physical_keys_reference_event_counts_exactly_reconciled":True,"n_windows_with_event_removed":int((win.events_native>win.events_unseen).sum()),
       "events_native_sum_over_physical_windows":int(win.events_native.sum()),"events_withheld_sum_over_physical_windows":int(win.events_unseen.sum()),
       "n_exact_equal_new_predictions":int((arr==0).sum()),"all_view_predictions_bit_identical":bool(f0.dtype==f1.dtype and f0.tobytes()==f1.tobytes()),
       "max_abs_view_difference_m":float(arr.max()),"max_abs_native_vs_historical_m":max_replay,
       "all_native_vs_historical_equal_at_float32":bool(np.array_equal(x.a_native_m.to_numpy(dtype=np.float32),x.historical_native_m.to_numpy(dtype=np.float32))),
       "mean_of_seed_metrics":meanrow,"ensemble":ensemble,"per_seed":rows[:3],
       "aggregation":"Sequence-level RMSE/absolute shift then equal weights across 23 sequences and three seeds. Ensemble averages three predictions per window before scoring. Counts in mean_of_seed_metrics cover 9,771 window-seed pairs."}
    summary["file_sha256"]={n:sha(a.out/n) for n in ["paired_summary.csv","paired_per_sequence.csv","scored_windows.parquet"]}
    (a.out/"verification.json").write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n")
    print(json.dumps({k:summary[k] for k in ["verified","n_pairs","n_exact_equal_new_predictions","n_windows_with_event_removed","max_abs_native_vs_historical_m","mean_of_seed_metrics","ensemble"]},indent=2))
if __name__=="__main__":main()

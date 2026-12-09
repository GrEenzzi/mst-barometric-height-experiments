"""Freeze 15 trained CNN holdout models, predict feature-only ADVIO intervals, then score.

The 0.75-Hz view is generated from original native events using the archived
PPN code. The original interval and ordered IMU inputs are shared across views.
No test labels or archived PPN test predictions are read before the blind file
has a separate, durable hash receipt.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import fcntl
import hashlib
import importlib
import json
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

KEY = ["fold", "sequence_id", "window_id"]
KSEED = [*KEY, "seed"]
COMMON = ["window_start", "window_end", "start_source_event_index", "end_source_event_index",
          "duration", "delta_h_physics", "events_native", "events_unseen"]
MODELS = ("cnn", "ppn")
VIEWS = ("native", "unseen")
SEEDS = (260730, 20260731, 314159)
SEEN = ("native", "causal_0p5hz", "causal_0p25hz")
TRAIN = (*SEEN, "random_thinning")
DRAWS = 10000
BOOT_SEED = 1100314
PPN_SCORED_HASH = "e31ef621e64556d16ab231281e9b61509bf157994a91c32ec5019e8a100268e0"
N_WINDOWS = 3257
N_SEQUENCES = 23


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(2**20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_json(path):
    return json.loads(path.read_text())


def seal_json(path, payload):
    if path.exists():
        if read_json(path) != payload:
            raise ValueError(f"Frozen artifact differs: {path}")
        return
    tmp = path.with_suffix(".part")
    tmp.write_text(json.dumps(payload, sort_keys=True, indent=2, allow_nan=False) + "\n")
    os.replace(tmp, path)


def write_table(df, path):
    tmp = path.with_suffix(".part")
    if path.suffix == ".parquet":
        df.to_parquet(tmp, index=False)
    else:
        df.to_csv(tmp, index=False)
    os.replace(tmp, path)


@contextmanager
def exclusive(path):
    with path.open("a+") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        yield


def archived_module(directory, name):
    # The two archived packages both name their helper "common". Isolate each
    # import so sys.path order cannot silently bind the wrong package helper.
    directory = Path(directory).resolve()
    old = {key: sys.modules.pop(key, None) for key in (name, "common")}
    sys.path.insert(0, str(directory))
    try:
        module = importlib.import_module(name)
        if Path(module.__file__).resolve() != directory / (name + ".py"):
            raise ImportError(f"Wrong source for {name}")
        return module
    finally:
        sys.path.pop(0)
        for key, prior in old.items():
            sys.modules.pop(key, None)
            if prior is not None:
                sys.modules[key] = prior


def freeze(work, repo, cnn, fair, folds):
    """Read only training receipts, preprocessing artifacts, and code."""
    inputs = work / "inputs"
    src = repo / "experiments/accuracy_upgrade/scripts"
    code = {"holdout_eval": Path(__file__), "holdout_train": Path(__file__).with_name("holdout_train.py"),
            "fair_cnn": Path(fair.__file__), "cnn_model": cnn / "src/model_tian2026_cnn_bilstm.py",
            "cnn_imu": cnn / "src/dataset_interval_sequence.py", "cnn_common": cnn / "src/common.py",
            "ppn_features": src / "window_data.py", "ppn_common": src / "common.py"}
    protocol = dict(
        duration_s=16, gain=1, held_view="causal_0p75hz", training_views=list(TRAIN),
        selection="inner native 16s sequence-macro RMSE", scalar_normalizer_views=list(SEEN),
        formula="prediction = physical endpoint height change + CNN residual. No gain fit.",
        comparison="unit-gain PPN trained without 0.75 Hz and fixed endpoint physics on identical intervals",
        bootstrap={"draws": DRAWS, "seed": BOOT_SEED, "unit": "complete ADVIO sequence",
                   "ci": "2.5th and 97.5th percentiles of paired sequence macro means, no multiplicity adjustment"},
        primary_estimand="mean_of_seed_metrics", secondary_estimand="ensemble",
        split_sha256=digest(repo / "splits/advio_grouped_cv.yaml"),
        expected_archived_ppn_scored_sha256=PPN_SCORED_HASH,
        ready_sha256=digest(inputs / "ready.json"),
        scripts_sha256={key: digest(p) for key, p in code.items()}, folds=[])
    input_state=read_json(inputs/"ready.json")
    if (tuple(input_state["views"]) != SEEN or tuple(input_state["training_views"]) != TRAIN
        or input_state["label_columns_read"] or set(input_state["files_sha256"]) != {"observations.parquet","scalar.npy","imu.npy"}
        or any(digest(inputs/k)!=h for k,h in input_state["files_sha256"].items())):
        raise ValueError("Training input cache differs from its preparation receipt")
    if len(folds) != 5:
        raise ValueError("Expected five locked folds")
    tests = []
    for n, fold in enumerate(folds):
        tests.extend(fold["test_groups"])
        if any(set(fold[a]) & set(fold[b]) for a,b in (
                ("test_groups","train_groups"),("test_groups","validation_groups"),("validation_groups","train_groups"))):
            raise ValueError("Overlapping fold roles")
        prep = inputs / f"fold_{n}"
        scalar_n = prep / "training_normalizer.json"
        imu_n = cnn / f"normalization/fold{n}.json"
        normal, imu = read_json(scalar_n), read_json(imu_n)
        if set(normal["train_groups"]) != set(fold["train_groups"]) or set(imu["train_groups"]) != set(fold["train_groups"]):
            raise ValueError("Wrong normalizer training population")
        meta = dict(fold=n, fold_id=fold["fold_id"], test_groups=list(fold["test_groups"]),
                    normalizer_sha256=digest(scalar_n), imu_normalizer_sha256=digest(imu_n),
                    prepare_sha256=digest(prep/"prepare.json"), runs=[])
        for seed in SEEDS:
            run = work / f"runs/fold{n}_seed{seed}"
            c = read_json(run/"complete.json")
            ckpt = digest(run/"best.pt")
            if not (c["fold"] == n and c["seed"] == seed and c["checkpoint_sha256"] == ckpt and
                    tuple(c["training_views"]) == TRAIN and tuple(c["normalizer_views"]) == SEEN and
                    c["normalizer_sha256"] == meta["normalizer_sha256"] and
                    c["imu_normalizer_sha256"] == meta["imu_normalizer_sha256"] and
                    c["outer_test_used_for_training"] is False and c["checkpoint_selection_view"] == "native" and
                    set(c["train_groups"]) == set(fold["train_groups"]) and
                    set(c["validation_groups"]) == set(fold["validation_groups"]) and
                    c["parameter_count"] == 144353 and c["held_out_view"] == protocol["held_view"] and
                    c["inputs_manifest_sha256"] == protocol["ready_sha256"] and
                    c["fair_trainer_sha256"] == protocol["scripts_sha256"]["fair_cnn"] and
                    c["holdout_trainer_sha256"] == protocol["scripts_sha256"]["holdout_train"]):
                raise ValueError(f"Training provenance mismatch for {run}")
            meta["runs"].append({"seed":seed, "checkpoint_sha256":ckpt, "complete_sha256":digest(run/"complete.json")})
        protocol["folds"].append(meta)
    if len(tests) != N_SEQUENCES or len(set(tests)) != N_SEQUENCES:
        raise ValueError("Incorrect cross-fold coverage")
    seal_json(work/"results/freeze.json", protocol)
    return protocol


def load_inputs(repo, n, fold, wd, ds, work):
    archive = repo / "experiments/accuracy_upgrade/cache"
    scalar_sensor = wd.SensorStore(archive/"sensors", cache_size=1)
    imu_sensor = ds.SensorStore(archive/"sensors")
    fields = ["sequence_id","window_id","window_start","window_end","start_source_event_index","end_source_event_index",
              "duration","delta_h_physics","p_start","p_end","event_timestamp_s","event_pressure_pa","event_anomaly",
              "target_rate_hz","native_event_count","fold_id"]
    native = pd.read_parquet(archive/f"final_locked/fold_{n}/test_features.parquet", columns=fields,
              filters=[("window_kind","=","duration"),("supported","=",True),("sampling_view","=","native"),
                       ("requested_duration_s","=",16.)]).sort_values(["sequence_id","window_id"]).reset_index(drop=True)
    if (set(native.sequence_id) != set(fold["test_groups"]) or set(native.fold_id) != {fold["fold_id"]} or
            native.window_id.duplicated().any() or native.empty):
        raise ValueError("Incorrect or duplicated native feature-only windows")
    idx = np.empty((len(native),2), dtype=np.int64)
    scalar = np.empty((len(native),2,34),dtype=np.float32)
    ordered = np.empty((len(native),120,6),dtype=np.float32)
    for i,row in enumerate(native.to_dict("records")):
        t,p = np.asarray(row["event_timestamp_s"]), np.asarray(row["event_pressure_pa"])
        keep = wd.causal_view_indices(t, .75)
        if (row["target_rate_hz"] != -1 or len(t) != row["native_event_count"] or keep[0] != 0 or keep[-1] != len(t)-1
            or np.any(np.diff(keep)<=0) or t[0] != row["window_start"] or t[-1] != row["window_end"]
            or p[0] != row["p_start"] or p[-1] != row["p_end"]):
            raise ValueError("Original native endpoints, order, or sampling descriptor disagree")
        idx[i] = [len(t),len(keep)]
        scalar[i,0] = wd.raw_features(row, scalar_sensor)[0]
        scalar[i,1] = wd.raw_features(dict(row, target_rate_hz=.75, sampling_view="causal_0p75hz"),
                                      scalar_sensor, selected=keep)[0]
        arr, why = ds.interval_sequence(imu_sensor, row["sequence_id"], row["window_start"], row["window_end"])
        if arr is None:
            raise ValueError(f"Ordered IMU interval unavailable: {row['window_id']} {why}")
        ordered[i] = arr
    keepcols = [0,1,2,3,6,13,14,*range(16,34)]
    if not (np.array_equal(scalar[:,0,keepcols], scalar[:,1,keepcols]) and
            np.all(scalar[:,0,15] == -1.) and np.all(scalar[:,1,15] == .75) and
            np.array_equal(scalar[:,:,7],idx) and np.isfinite(scalar).all() and np.isfinite(ordered).all()):
        raise ValueError("Held view altered an invariant input or invalid data")
    # The training-side cross-fold feature-only inventory has all intervals in
    # other folds. Use it only to check equality of native inputs, without labels.
    cols = ["sequence_id","window_id","window_start","window_end","delta_h_physics"]
    cache = pd.read_parquet(work/"inputs/observations.parquet", columns=cols)
    cache["cache_index"] = np.arange(len(cache))
    joined = native[cols].merge(cache, on=cols, how="left",validate="one_to_one",sort=False)
    if joined.cache_index.isna().any():
        raise ValueError("CNN native feature cache missing interval")
    ix = joined.cache_index.to_numpy(np.int64)
    if not np.array_equal(ordered, np.load(work/"inputs/imu.npy", mmap_mode="r")[ix]):
        raise ValueError("Independently constructed IMU disagrees with original CNN native data")
    if not np.array_equal(scalar[:,0],np.load(work/"inputs/scalar.npy", mmap_mode="r")[ix,0]):
        raise ValueError("Native raw features disagree with original CNN scalar data")
    meta=native[["sequence_id","window_id",*COMMON[:-2]]].copy()
    meta["events_native"],meta["events_unseen"]=idx.T
    meta["fold"]=n
    return meta, scalar, ordered


@torch.inference_mode()
def blind_predict(repo, cnn, work, fair, device, folds, protocol):
    wd = archived_module(repo/"experiments/accuracy_upgrade/scripts", "window_data")
    ds = archived_module(cnn/"src", "dataset_interval_sequence")
    pieces=[]
    for n, f in enumerate(folds):
        state = protocol["folds"][n]
        meta,x,imu = load_inputs(repo,n,f,wd,ds,work)
        scalarpath=work/f"inputs/fold_{n}/training_normalizer.json"
        imupath=cnn/f"normalization/fold{n}.json"
        if digest(scalarpath) != state["normalizer_sha256"] or digest(imupath) != state["imu_normalizer_sha256"]:
            raise ValueError("A normalizer changed after freezing")
        snorm=wd.WindowNormalizer.load(scalarpath)
        if tuple(snorm.scalar_feature_names) != tuple(wd.SCALAR_FEATURE_NAMES):
            raise ValueError("Scalar feature ordering differs from training")
        def tensor(raw):
            return torch.as_tensor(np.asarray(raw, np.float32), device=device)
        xnorm=[tensor(snorm.scalar(x[:,v])) for v in range(2)]
        imu=tensor(ds.ChannelNormalizer.from_json(imupath).transform(imu))
        phy=tensor(meta.delta_h_physics)
        for rec in state["runs"]:
            seed=rec["seed"]; path=work/f"runs/fold{n}_seed{seed}/best.pt"
            if digest(path) != rec["checkpoint_sha256"]:
                raise ValueError(f"Model changed after freezing: {path}")
            model = fair.model_instance().to(device)
            model.load_state_dict(torch.load(path,map_location=device,weights_only=True))
            frame=meta.assign(seed=seed)
            for view,sc in zip(VIEWS,xnorm):
                frame[f"cnn_{view}_m"]=fair.predict(model,imu,sc,phy)
            pieces.append(frame)
    df=pd.concat(pieces,ignore_index=True)
    validate_inventory(df,folds)
    return df


def validate_inventory(df,folds):
    if (len(df) != N_WINDOWS*len(SEEDS) or df[KSEED].isna().any().any() or df.duplicated(KSEED).any()
            or set(df.seed) != set(SEEDS) or df.groupby(KEY).size().ne(len(SEEDS)).any()
            or df.groupby("sequence_id").fold.nunique().ne(1).any()
            or df.groupby("window_id").sequence_id.nunique().ne(1).any()
            or df[COMMON].isna().any().any() or df.groupby(KEY)[COMMON].nunique().ne(1).any().any()
            or not np.isfinite(df.select_dtypes("number").to_numpy()).all()
            or len(folds)!=5 or set(df.fold)!=set(range(5))):
        raise ValueError("Incomplete or inconsistent locked paired predictions")
    for n,f in enumerate(folds):
        if set(df.loc[df.fold.eq(n),"sequence_id"]) != set(f["test_groups"]):
            raise ValueError("Test role mismatch")


def match_reference(blind,repo,ppn,folds):
    """Strict one-to-one join. This stage is entered after the blind seal."""
    historical=ppn/"scored_windows.parquet"
    if (digest(historical) != PPN_SCORED_HASH or
        read_json(ppn/"unseen_complete.json")["file_sha256"][historical.name] != PPN_SCORED_HASH):
        raise ValueError("Historical holdout comparison archive does not match locked evidence")
    archived=pd.read_parquet(historical,columns=[*KSEED,*COMMON,"reference_m","prediction_native_m","prediction_unseen_m"])
    paired=blind.merge(archived,on=KSEED,how="outer",suffixes=("","_arch"),validate="one_to_one",indicator=True)
    if not paired.pop("_merge").eq("both").all():
        raise ValueError("CNN and holdout-trained PPN physical test inventories differ")
    for k in COMMON:
        if not np.array_equal(paired[k],paired.pop(k+"_arch")):
            raise ValueError(f"PPN and CNN invariant differs: {k}")
    label_hashes={}
    independent=[]
    for n in range(len(folds)):
        path=repo/f"experiments/accuracy_upgrade/cache/final_locked/fold_{n}/test_labels.parquet"
        wanted=paired.loc[paired.fold.eq(n), ["window_id"]].drop_duplicates()
        labels=pd.read_parquet(path, columns=["window_id","delta_h_reference"],filters=[("sampling_view","=","native"),
                                  ("window_id","in",wanted.window_id.to_list())])
        independent.append(wanted.merge(labels,on="window_id",how="left",validate="one_to_one").assign(fold=n))
        label_hashes[f"fold_{n}"]=digest(path)
    paired=paired.merge(pd.concat(independent),on=["fold","window_id"],how="left",validate="many_to_one")
    if not np.array_equal(paired.pop("delta_h_reference"),paired.reference_m):
        raise ValueError("Reference differs from original native test labels")
    paired=paired.rename(columns={f"prediction_{v}_m":f"ppn_{v}_m" for v in VIEWS})
    validate_inventory(paired,folds)
    if paired.groupby(KEY).reference_m.nunique().ne(1).any():
        raise ValueError("Reference varies across seed")
    return paired, label_hashes


def sequence_scores(df):
    """One RMSE per complete sequence and one same-window mean absolute shift."""
    output=[]
    for seq,g in df.groupby("sequence_id",sort=True):
        ref=g["reference_m"].to_numpy(np.float64)
        def rmse(col):
            return float(np.square(g[col].to_numpy(np.float64)-ref).mean() ** .5)
        rec=dict(sequence_id=seq,fold=int(g.fold.iloc[0]),n_windows=len(g),physics_rmse_m=rmse("delta_h_physics"),
                 identical_retention_fraction=float((g.events_native==g.events_unseen).mean()))
        for m in MODELS:
            for v in VIEWS:
                rec[f"{m}_{v}_rmse_m"]=rmse(f"{m}_{v}_m")
                rec[f"{m}_minus_physics_{v}_rmse_m"]=rec[f"{m}_{v}_rmse_m"]-rec["physics_rmse_m"]
            rec[f"{m}_delta_rmse_m"]=rec[f"{m}_unseen_rmse_m"]-rec[f"{m}_native_rmse_m"]
            rec[f"{m}_paired_prediction_mae_m"]=float(np.abs(
                g[f"{m}_unseen_m"].to_numpy(np.float64)-g[f"{m}_native_m"].to_numpy(np.float64)).mean())
        for metric in ("native_rmse_m","unseen_rmse_m","delta_rmse_m","paired_prediction_mae_m"):
            rec[f"cnn_minus_ppn_{metric}"]=rec["cnn_"+metric]-rec["ppn_"+metric]
        output.append(rec)
    return pd.DataFrame(output)


def summarize(paired):
    per_seed=pd.concat([sequence_scores(paired.loc[paired.seed.eq(s)]).assign(estimand=f"seed_{s}") for s in SEEDS],
                       ignore_index=True)
    keys=["sequence_id","fold","n_windows"]
    metrics=[k for k in per_seed if k not in [*keys,"estimand"]]
    mean_seeds=per_seed.groupby(keys,as_index=False,sort=True)[metrics].mean().assign(estimand="mean_of_seed_metrics")
    # Mean in float64 before scoring to avoid aggregate rounding of float32 network output.
    pred=[f"{m}_{v}_m" for m in MODELS for v in VIEWS]
    agg={k:"first" for k in [*COMMON,"reference_m"]}
    ensemble=paired.astype({k:"float64" for k in pred}).groupby(KEY,as_index=False,sort=True).agg(
        {**agg,**{k:"mean" for k in pred}})
    seq=pd.concat([mean_seeds,sequence_scores(ensemble).assign(estimand="ensemble"),per_seed],ignore_index=True)
    summary=[]
    for name,g in seq.groupby("estimand",sort=False):
        g=g.sort_values("sequence_id")
        if len(g) != N_SEQUENCES or g.n_windows.sum() != N_WINDOWS:
            raise ValueError("Unexpected sequence or physical interval coverage")
        rec=dict(estimand=name,n_sequences=len(g),n_windows=int(g.n_windows.sum()))
        draws=np.random.default_rng(BOOT_SEED).integers(len(g),size=(DRAWS,len(g)))
        for m in metrics:
            x=g[m].to_numpy(np.float64)
            rec[m]=float(x.mean())
            rec[m+"_ci025"],rec[m+"_ci975"]=np.quantile(x[draws].mean(axis=1),[.025,.975])
        summary.append(rec)
    return seq,pd.DataFrame(summary)


def check_source_replay(seq,summary,ppn):
    mapping={"physics_rmse_m":"physics_rmse_m","ppn_native_rmse_m":"native_rmse_m",
             "ppn_unseen_rmse_m":"unseen_rmse_m","ppn_delta_rmse_m":"delta_rmse_m",
             "ppn_paired_prediction_mae_m":"paired_prediction_mae_m","identical_retention_fraction":"identical_retention_fraction"}
    receipt=read_json(ppn/"unseen_complete.json")
    for frame,keys,name in ((seq,["sequence_id","fold","n_windows","estimand"],"paired_per_sequence.csv"),
                            (summary,["estimand","n_sequences","n_windows"],"paired_summary.csv")):
        if digest(ppn/name) != receipt["file_sha256"][name]:
            raise ValueError(f"Prior PPN table digest mismatch: {name}")
        old=pd.read_csv(ppn/name).query("analysis == 'unit_gain'").set_index(keys).sort_index()
        now=frame.set_index(keys).sort_index()
        if not old.index.equals(now.index):
            raise ValueError(f"PPN unit-gain replay support changed: {name}")
        for new_k,old_k in mapping.items():
            for suffix in ("","_ci025","_ci975"):
                if old_k+suffix in old and new_k+suffix in now:
                    if not np.allclose(now[new_k+suffix],old[old_k+suffix],atol=1e-10,rtol=0):
                        raise ValueError(f"PPN unit-gain replay disagrees: {name} {old_k+suffix}")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo",required=True,type=Path)
    p.add_argument("--work",required=True,type=Path)
    p.add_argument("--cnn-root",type=Path)
    p.add_argument("--fair-root",type=Path)
    p.add_argument("--ppn-holdout",required=True,type=Path,help="Prior unseen evaluation directory containing scored_windows.parquet")
    p.add_argument("--device",default="cpu")
    p.add_argument("--freeze-only",action="store_true")
    args=p.parse_args()
    repo,work,ppn=[x.resolve() for x in (args.repo,args.work,args.ppn_holdout)]
    from holdout_train import configure
    fair,cnn=configure(repo,args.cnn_root,args.fair_root)
    cnn=cnn.resolve()
    for source in (repo/"experiments/accuracy_upgrade",cnn,ppn):
        if source == work or source in work.parents or work in source.parents:
            raise ValueError(f"Evaluation outputs overlap frozen source {source}")
    folds=fair.get_folds(repo)
    results=work/"results";results.mkdir(exist_ok=True,parents=True)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
    torch.set_num_threads(max(1,int(os.environ.get("OMP_NUM_THREADS","1"))))
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    with exclusive(results/"eval.lock"):
        protocol=freeze(work,repo,cnn,fair,folds)
        freeze_hash=digest(results/"freeze.json")
        if args.freeze_only:
            print(f"Frozen {5*len(SEEDS)} checkpoints: {freeze_hash}",flush=True)
            return
        product=results/"complete.json"
        if product.exists():
            receipt=read_json(product)
            if not all(digest(results/name)==v for name,v in receipt["file_sha256"].items()):
                raise ValueError("A completed product was changed")
            return
        blindfile=results/"blind_paired_predictions.parquet"
        blindreceipt=results/"blind_receipt.json"
        if not blindreceipt.exists():
            blind=blind_predict(repo,cnn,work,fair,torch.device(args.device),folds,protocol)
            write_table(blind,blindfile)
            seal_json(blindreceipt,dict(freeze_sha256=freeze_hash,blind_sha256=digest(blindfile),n_rows=len(blind),
                device=str(args.device),torch_version=str(torch.__version__),
                outer_labels_read_before_prediction=False,archived_comparison_read_before_prediction=False))
        bh=read_json(blindreceipt)
        if bh["freeze_sha256"]!=freeze_hash or bh["blind_sha256"]!=digest(blindfile):
            raise ValueError("Blind prediction seal check failed")
        blind=pd.read_parquet(blindfile)
        validate_inventory(blind,folds)
        if set(["reference_m","delta_h_reference","ppn_native_m","ppn_unseen_m"]) & set(blind):
            raise ValueError("Blind output carried target or comparator data")
        scored,labels=match_reference(blind,repo,ppn,folds)
        seq,summary=summarize(scored)
        check_source_replay(seq,summary,ppn)
        for df,name in ((scored,"scored_windows.parquet"),(seq,"paired_per_sequence.csv"),(summary,"paired_summary.csv")):
            write_table(df,results/name)
        artifacts=["freeze.json","blind_receipt.json",blindfile.name,"scored_windows.parquet","paired_per_sequence.csv","paired_summary.csv"]
        seal_json(product,dict(file_sha256={name:digest(results/name) for name in artifacts},n_outer_sequences=N_SEQUENCES,
            n_intervals_per_seed=N_WINDOWS,n_checkpoints=5*len(SEEDS),seeds=list(SEEDS),
            ppn_scored_sha256=PPN_SCORED_HASH,native_label_sha256=labels,
            archived_ppn_unit_gain_summary_and_sequences_reproduced=True,
            comparison="CNN minus holdout-trained PPN; unseen minus native; signed values in metres",
            primary="mean_of_seed_metrics",secondary="ensemble",perfloc_loaded=False))
        print(summary[["estimand","physics_rmse_m","cnn_native_rmse_m","cnn_unseen_rmse_m","cnn_delta_rmse_m",
                       "cnn_paired_prediction_mae_m","cnn_minus_ppn_unseen_rmse_m"]].to_string(index=False),flush=True)


if __name__=="__main__":
    main()

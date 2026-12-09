"""Freeze all native-only B checkpoints; generate blind paired native/0.75 Hz predictions;
join the historical A/C5 native and C4 held-rule comparisons on the same fold/seed/window.
Primary estimates average seed-specific metrics within sequence, then average sequences.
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
PRED = ("a_native_m","b_native_m","b_unseen_m","c5_native_m","c4_native_m","c4_unseen_m")
VIEWS = ("native", "unseen")
SEEDS = (260730, 20260731, 314159)
SEEN = TRAIN = ("native",)
DRAWS = 10000
BOOT_SEED = 1100314
C4_HASH = "a38af108e850184f7e42fa581d544c6d14f32db3c6976594c3e3a51606254ff7"
AC5_HASH = "372efce618ce1b7b56742749d8d863e77384de46a278762e9928ea6813b32651"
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
    code = {"predeclared_protocol":Path(__file__).with_name("protocol.json"), "native_eval": Path(__file__), "native_train": Path(__file__).with_name("native_train.py"),
            "fair_cnn": Path(fair.__file__), "cnn_model": cnn / "src/model_tian2026_cnn_bilstm.py",
            "cnn_imu": cnn / "src/dataset_interval_sequence.py", "cnn_common": cnn / "src/common.py",
            "ppn_features": src / "window_data.py", "ppn_common": src / "common.py"}
    protocol = dict(
        duration_s=16, gain=1, held_view="causal_0p75hz", training_views=list(TRAIN),
        selection="inner native 16s sequence-macro RMSE", scalar_normalizer_views=list(SEEN),
        formula="prediction = physical endpoint height change + CNN residual. No gain fit.",
        comparison="A native unexpanded CNN, B native-only expanded CNN, C5 full five-policy expanded CNN, C4 four-policy holdout expanded CNN",
        scalar_constant_handling="Fit native train only; mask train-constant coordinates for both native and 0.75 Hz inference",
        bootstrap={"draws": DRAWS, "seed": BOOT_SEED, "unit": "complete ADVIO sequence",
                   "ci": "2.5th and 97.5th percentiles of paired sequence macro means, no multiplicity adjustment"},
        primary_estimand="mean_of_seed_metrics", secondary_estimand="ensemble",
        split_sha256=digest(repo / "splits/advio_grouped_cv.yaml"),
        expected_archived_ac5_sha256=AC5_HASH, expected_archived_c4_sha256=C4_HASH,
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
        from native_train import check_norm
        check_norm(fair,prep,n,fold)
        if digest(prep/"prepare.json") != input_state["fold_audit_sha256"][str(n)]:
            raise ValueError("Fold preprocessing changed after native cache construction")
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
                    c["native_trainer_sha256"] == protocol["scripts_sha256"]["native_train"] and
                    np.array_equal(c["constant_scalar_indices"], np.flatnonzero(normal["scalar_mask"]))):
                raise ValueError(f"Training provenance mismatch for {run}")
            if np.asarray(normal["scalar_mask"]).shape != (34,) or not normal["scalar_mask"][15]:
                raise ValueError("Native-only policy descriptor was not frozen inactive")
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
        from native_train import normalize_scalar
        snorm=read_json(scalarpath)
        if tuple(snorm["scalar_feature_names"]) != tuple(wd.SCALAR_FEATURE_NAMES):
            raise ValueError("Scalar feature ordering differs from archived raw sensor extractor")
        def tensor(raw):
            return torch.as_tensor(np.asarray(raw, np.float32), device=device)
        xx=[normalize_scalar(x[:,v],snorm) for v in range(2)]
        mask=np.asarray(snorm["scalar_mask"],dtype=bool)
        if any(np.any(z[:,mask] != 0) or not np.isfinite(z).all() for z in xx):
            raise ValueError("Nonzero train-constant channel or invalid normalized input")
        xnorm=[tensor(z) for z in xx]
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
                frame[f"b_{view}_m"]=fair.predict(model,imu,sc,phy)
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



def match_reference(blind,repo,ac5,c4,folds):
    if digest(ac5) != AC5_HASH or digest(c4) != C4_HASH:
        raise ValueError("Historical scored window hash mismatch")
    if read_json(c4.parent/"complete.json")["file_sha256"][c4.name] != C4_HASH:
        raise ValueError("Four-policy archive receipt differs")
    def join(df,right,common):
        g=df.merge(right,on=KSEED,how="outer",suffixes=("","_other"),validate="one_to_one",indicator=True)
        if not g.pop("_merge").eq("both").all():
            raise ValueError("Unequal fold/seed/sequence/window inventories")
        for k in common:
            if not np.array_equal(g[k],g.pop(k+"_other")):
                raise ValueError(f"Physical test interval invariant differs: {k}")
        return g
    old4=pd.read_parquet(c4,columns=[*KSEED,*COMMON,"reference_m","cnn_native_m","cnn_unseen_m"]).rename(
         columns={"cnn_native_m":"c4_native_m","cnn_unseen_m":"c4_unseen_m"})
    paired=join(blind,old4,COMMON)
    old_common=["delta_h_reference","delta_h_physics","window_start","window_end"]
    old5=pd.read_parquet(ac5,columns=[*KSEED,*old_common,"baseline_prediction_m","fair_cnn_m"]).rename(
          columns={"baseline_prediction_m":"a_native_m","fair_cnn_m":"c5_native_m","delta_h_reference":"reference_m"})
    paired=join(paired,old5,["reference_m",*old_common[1:]])
    labels={}; independent=[]
    for n in range(len(folds)):
        path=repo/f"experiments/accuracy_upgrade/cache/final_locked/fold_{n}/test_labels.parquet"
        wanted=paired.loc[paired.fold.eq(n),["window_id"]].drop_duplicates()
        values=pd.read_parquet(path,columns=["window_id","delta_h_reference"],
                   filters=[("sampling_view","=","native"),("window_id","in",wanted.window_id.to_list())])
        independent.append(wanted.merge(values,on="window_id",how="left",validate="one_to_one").assign(fold=n))
        labels[f"fold_{n}"]=digest(path)
    paired=paired.merge(pd.concat(independent),on=["fold","window_id"],how="left",validate="many_to_one")
    if not np.array_equal(paired.pop("delta_h_reference"),paired.reference_m):
        raise ValueError("Freshly loaded original labels differ")
    validate_inventory(paired,folds)
    if paired.groupby(KEY).reference_m.nunique().ne(1).any():
        raise ValueError("Reference differs across seeds")
    return paired,labels


def scores(df):
    rows=[]
    for seq,g in df.groupby("sequence_id",sort=True):
        ref=g.reference_m.to_numpy(np.float64)
        pred={c:g[c].to_numpy(np.float64) for c in PRED}
        rec=dict(sequence_id=seq, fold=int(g.fold.iloc[0]), n_windows=len(g))
        for c,arr in pred.items():
            rec[c[:-2]+"_rmse_m"]=float(np.sqrt(np.mean((arr-ref)**2)))
        rec["physics_rmse_m"]=float(np.sqrt(np.mean((g.delta_h_physics.to_numpy(np.float64)-ref)**2)))
        for m in ("b","c4"):
            rec[m+"_shift_m"]=float(np.abs(pred[m+"_unseen_m"]-pred[m+"_native_m"]).mean())
            rec[m+"_delta_rmse_m"]=rec[m+"_unseen_rmse_m"]-rec[m+"_native_rmse_m"]
        for x,y,metric in (("b","a","native_rmse_m"),("c5","b","native_rmse_m"),("c5","a","native_rmse_m"),
                           ("c4","b","native_rmse_m"),("c4","b","unseen_rmse_m"),
                           ("c4","b","shift_m"),("c4","b","delta_rmse_m")):
            rec[f"{x}_minus_{y}_{metric}"]=rec[f"{x}_{metric}"]-rec[f"{y}_{metric}"]
        rows.append(rec)
    return pd.DataFrame(rows)


def summarize(df):
    keys=["sequence_id","fold","n_windows"]
    per_seed=pd.concat([scores(df.loc[df.seed.eq(s)]).assign(estimand=f"seed_{s}") for s in SEEDS],ignore_index=True)
    metrics=[k for k in per_seed if k not in [*keys,"estimand"]]
    mean_seeds=per_seed.groupby(keys,as_index=False,sort=True)[metrics].mean().assign(estimand="mean_of_seed_metrics")
    agg={**{k:"first" for k in [*COMMON,"reference_m"]},**{k:"mean" for k in PRED}}
    ensemble=df.astype({k:"float64" for k in PRED}).groupby(KEY,as_index=False,sort=True).agg(agg)
    seq=pd.concat([mean_seeds,scores(ensemble).assign(estimand="ensemble"),per_seed],ignore_index=True)
    result=[]
    for kind,g in seq.groupby("estimand",sort=False):
        g=g.sort_values("sequence_id")
        if len(g)!=N_SEQUENCES or g.n_windows.sum()!=N_WINDOWS:
            raise ValueError("Incomplete sequence support")
        draws=np.random.default_rng(BOOT_SEED).integers(len(g),size=(DRAWS,len(g)))
        row={"estimand":kind,"n_sequences":len(g),"n_windows":int(g.n_windows.sum())}
        for metric in metrics:
            x=g[metric].to_numpy(np.float64)
            row[metric]=float(x.mean())
            row[metric+"_ci025"],row[metric+"_ci975"]=np.quantile(x[draws].mean(axis=1),[.025,.975])
            if "_minus_" in metric:
                row[metric+"_n_lower"]=int((x<0).sum())
                row[metric+"_n_tied"]=int((x==0).sum())
        result.append(row)
    return seq,pd.DataFrame(result)


def source_replay(seq,summary,ac5,c4):
    original=read_json(ac5.parent/"summary.json")["sequence_macro_16s_rmse_m"]
    primary=summary.set_index("estimand").loc["mean_of_seed_metrics"]
    for arch,new in (("physics_rmse_m","physics_rmse_m"),("original_cnn_rmse_m","a_native_rmse_m"),
                     ("fair_cnn_rmse_m","c5_native_rmse_m")):
        if not np.isclose(original[arch],primary[new],rtol=0,atol=1e-10):
            raise ValueError(f"Failed full-policy archive score replay: {new}")
    receipt=read_json(c4.parent/"complete.json")
    for name,df,keys in (("paired_summary.csv",summary,["estimand"]),
                         ("paired_per_sequence.csv",seq,["sequence_id","fold","n_windows","estimand"])):
        p=c4.parent/name
        if digest(p)!=receipt["file_sha256"][name]:
            raise ValueError("Four-policy comparison metric receipt mismatch")
        old=pd.read_csv(p).set_index(keys).sort_index()
        new=df.set_index(keys).sort_index()
        if not old.index.equals(new.index):
            raise ValueError("Four-policy sequence coverage differs")
        for a,b in (("cnn_native_rmse_m","c4_native_rmse_m"),("cnn_unseen_rmse_m","c4_unseen_rmse_m"),
                    ("cnn_delta_rmse_m","c4_delta_rmse_m"),("cnn_paired_prediction_mae_m","c4_shift_m")):
            for suffix in ("","_ci025","_ci975"):
                if a+suffix in old and not np.allclose(old[a+suffix],new[b+suffix],rtol=0,atol=1e-10):
                    raise ValueError(f"Failed 4-policy archived metric replay: {a+suffix}")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("repo","work"):
        p.add_argument("--"+name,required=True,type=Path)
    for name in ("cnn-root","fair-root","ac5","c4"):
        p.add_argument("--"+name,type=Path)
    p.add_argument("--device",default="cuda")
    p.add_argument("--freeze-only",action="store_true")
    a=p.parse_args()
    repo=a.repo.resolve();work=a.work.resolve()
    ac5=(a.ac5 or repo/"experiments/mst_resub_20261125/results/cnn/results/window_predictions.parquet").resolve()
    c4=(a.c4 or repo/"experiments/mst_cnn_holdout_20261206/work/results/scored_windows.parquet").resolve()
    from native_train import configure
    fair,cnn=configure(repo,a.cnn_root,a.fair_root)
    for source in (repo/"experiments/accuracy_upgrade",cnn,ac5.parent,c4.parent):
        if source==work or source in work.parents or work in source.parents:
            raise ValueError(f"Outputs overlap frozen archive {source}")
    folds=fair.get_folds(repo)
    results=work/"results";results.mkdir(exist_ok=True,parents=True)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
    torch.set_num_threads(max(1,int(os.environ.get("OMP_NUM_THREADS","1"))))
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    with exclusive(results/"eval.lock"):
        protocol=freeze(work,repo,cnn,fair,folds)
        freeze_hash=digest(results/"freeze.json")
        if a.freeze_only:
            print(f"Frozen 15 B checkpoints: {freeze_hash}",flush=True)
            return
        done=results/"complete.json"
        if done.exists():
            if not all(digest(results/name)==v for name,v in read_json(done)["file_sha256"].items()):
                raise ValueError("Completed artifact changed")
            return
        blindfile=results/"blind_paired_predictions.parquet"
        receipt=results/"blind_receipt.json"
        if not receipt.exists():
            blind=blind_predict(repo,cnn,work,fair,torch.device(a.device),folds,protocol)
            write_table(blind,blindfile)
            seal_json(receipt,dict(freeze_sha256=freeze_hash,blind_sha256=digest(blindfile),n_rows=len(blind),
                device=str(a.device),torch_version=str(torch.__version__),outer_labels_read_before_prediction=False,
                archived_comparison_read_before_prediction=False))
        bh=read_json(receipt)
        if bh["freeze_sha256"]!=freeze_hash or bh["blind_sha256"]!=digest(blindfile):
            raise ValueError("Blind prediction seal mismatch")
        blind=pd.read_parquet(blindfile)
        if set(blind)!=set([*KSEED,*COMMON,"b_native_m","b_unseen_m"]):
            raise ValueError("Unexpected blind columns")
        validate_inventory(blind,folds)
        scored,labels=match_reference(blind,repo,ac5,c4,folds)
        seq,summary=summarize(scored)
        source_replay(seq,summary,ac5,c4)
        for d,n in ((scored,"scored_windows.parquet"),(seq,"paired_per_sequence.csv"),(summary,"paired_summary.csv")):
            write_table(d,results/n)
        files=["freeze.json",receipt.name,blindfile.name,"scored_windows.parquet","paired_per_sequence.csv","paired_summary.csv"]
        seal_json(done,dict(file_sha256={n:digest(results/n) for n in files},seeds=list(SEEDS),n_checkpoints=15,
            windows_per_seed=N_WINDOWS,n_sequences=N_SEQUENCES,native_label_sha256=labels,ac5_sha256=AC5_HASH,
            c4_sha256=C4_HASH,archive_score_replayed=True,primary="mean_of_seed_metrics",secondary="ensemble",
            comparison="B minus A and C5 minus B on native; C4 minus B on native and unseen; shifts are mean absolute paired prediction changes",
            endpoint_matching=True,test_selection=False,perfloc_loaded=False))
        print(summary[["estimand","a_native_rmse_m","b_native_rmse_m","c5_native_rmse_m","b_unseen_rmse_m",
                      "c4_unseen_rmse_m","b_shift_m","c4_shift_m"]].to_string(index=False),flush=True)


if __name__=="__main__":
    main()

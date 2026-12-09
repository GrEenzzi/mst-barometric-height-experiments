"""Independent audit of GRU-PPN fold roles, weights, validation checkpoints and physical head."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch
import yaml

SEEDS=(260730,20260731,314159)
SEEN=("native","causal_0p5hz","causal_0p25hz")
PPN_SCALARS=34
WINDOW_LOSS={"consistency":0.,"long":.1,"terminal":.1,"physics":.001,"smooth":0.}


def sha(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda:f.read(2**20),b""):
            h.update(b)
    return h.hexdigest()


def get(p):
    return json.loads(p.read_text())


def check(condition,reason):
    if not condition:
        raise ValueError(reason)


def audit_run(paths,f,seed,split):
    run=paths["runs"]/split["fold_id"]/f"seed_{seed}"/"L0"
    completion=get(run/"gru_complete.json"); summ=get(run/"run_summary.json")
    ch=torch.load(run/"best_checkpoint.pt",map_location="cpu",weights_only=False)
    state=ch["model_state"]; meta=ch["provenance"]
    same_sources=(sha(run/"best_checkpoint.pt")==completion["checkpoint_sha256"]==summ["checkpoint_sha256"] and
                  sha(run/"validation_predictions.parquet")==summ["validation_prediction_sha256"] and
                  sha(paths["prep"]/f"fold_{f}"/"training_normalizer.json")==completion["scalar_normalizer_sha256"] and
                  sha(paths["norm"]/f"fold{f}.json")==completion["imu_normalizer_sha256"] and
                  sha(paths["config"])==completion["config_source_sha256"] and
                  sha(paths["split"])==completion["split_sha256"])
    check(same_sources,f"Fold {f}, seed {seed}: source/weight identity mismatch")
    check(completion["fold"]==f and meta["fold"]==split["fold_id"] and meta["seed"]==seed,"fold or seed")
    check(tuple(meta["training_views"])==(*SEEN,"random_thinning") and tuple(meta["normalizer_views"])==SEEN and
          meta["checkpoint_selection_view"]=="native" and meta["loss_weights"]==WINDOW_LOSS and meta["beta"]==1,"protocol")
    check(not meta["outer_test_sequences_loaded"] and not meta["perfloc_loaded"]
          and set(meta["inner_validation_sequences"])==set(split["validation_groups"])
          and set(meta["inner_training_sequences"])==set(split["train_groups"])
          and set(ch["normalizer"]["train_groups"])==set(split["train_groups"]),"fold roles")
    params=sum(v.numel() for v in state.values())
    variance=sum(v.numel() for k,v in state.items() if k.startswith("variance_head."))
    dims=[tuple(state[k].shape) for k in ("imu_gru.weight_ih_l0","imu_gru.weight_hh_l0","encoder.network.0.weight","parameter_head.weight")]
    check(params==7747 and params-variance==7682 and dims==[(24,6),(24,8),(64,42),(2,64)],"inference model shape or count")
    check(all(bool(torch.isfinite(a).all()) for a in state.values()),"weights not finite")
    history=pd.read_csv(run/"training_history.csv")
    check(history.epoch.tolist()==list(range(len(history))) and len(history)<=90,"epoch inventory")
    score=float("inf"); best=None; stalled=0
    for e,x in enumerate(history.rmse_16s_m):
        if x < score-1e-8:
            score=float(x); best=e; stalled=0
        else:
            stalled+=1
        if stalled==15 and e != len(history)-1:
            raise ValueError("Training continued beyond early stop")
    check((len(history)==90 or stalled==15) and best==summ["best_epoch"]==ch["best_epoch"] and
          np.isclose(score,completion["native_validation_rmse_16s_m"],atol=1e-12,rtol=0),"best selection")
    valid=pd.read_parquet(run/"validation_predictions.parquet")
    check(set(valid.sequence_id)==set(split["validation_groups"]) and set(valid.sampling_view)=={"native"},"validation role/view")
    v=valid.loc[valid.requested_duration_s.eq(16.)]
    check(v.window_id.is_unique and len(v)>0,"native selection windows duplicated")
    restored=np.sqrt(np.square(v.prediction_m.astype(float)-v.reference_m.astype(float)).mean())
    check(np.isclose(restored,score,atol=1e-10,rtol=0),"saved selected-validation score")
    return {"fold":f,"seed":seed,"epochs":len(history),"selected_epoch_zero_indexed":best,
            "selected_native_val_rmse_m":score,"n_selected_native_val_windows":len(v),
            "weights_sha256":completion["checkpoint_sha256"],"variance_head_parameters":variance,
            "height_path_parameters":params-variance}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo",required=True,type=Path)
    parser.add_argument("--work",required=True,type=Path)
    parser.add_argument("--receipt",required=True,type=Path)
    args=parser.parse_args(); repo=args.repo.resolve(); work=args.work.resolve()
    paths={"runs":work/"checkpoints/focused_full/ppn_affine","prep":work/"cache/dev",
           "norm":repo/"experiments/tian2026_cnn_bilstm_cross_dataset/normalization",
           "config":repo/"experiments/accuracy_upgrade/configs/base.yaml","split":repo/"splits/advio_grouped_cv.yaml"}
    folds=yaml.safe_load(paths["split"].read_text())["folds"]
    results=[audit_run(paths,i,s,f) for i,f in enumerate(folds) for s in SEEDS]
    record={"verified":True,"checkpoints":len(results),"outer_test_scores_or_labels_read":False,
            "created_utc":datetime.now(timezone.utc).isoformat(),"script_sha256":sha(Path(__file__)),
            "runs":results}
    args.receipt.parent.mkdir(parents=True,exist_ok=True)
    tmp=args.receipt.with_suffix(".partial")
    tmp.write_text(json.dumps(record,indent=2,allow_nan=False)+"\n")
    os.replace(tmp,args.receipt)
    print(f"Verified {len(results)} training checkpoints and reproduced their selection from native validation")

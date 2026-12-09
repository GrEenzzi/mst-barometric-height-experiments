#!/usr/bin/env python3
"""Replay archived temporal PPN weights and both physical coefficients using feature-only input files."""
from pathlib import Path
import argparse
import hashlib
import json
import os

import numpy as np
import pandas as pd
import torch
from torch import nn
import yaml


def sha(path):
    result = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def read(path):
    return json.loads(path.read_text())


def ensure(condition, explanation):
    if not condition:
        raise ValueError(explanation)


class ReplayModel(nn.Module):
    """Prediction pathway only. Checkpoint keys match the separately trained model."""
    def __init__(self):
        super().__init__()
        self.imu_gru = nn.GRU(6, 8, batch_first=True)
        self.encoder = nn.Module()
        self.encoder.network = nn.Sequential(nn.Linear(42, 64), nn.LayerNorm(64), nn.SiLU(),
                                             nn.Linear(64, 64), nn.LayerNorm(64), nn.SiLU())
        self.parameter_head = nn.Linear(64, 2)

    def forward(self, scalar, imu, physics, elapsed):
        _, hidden = self.imu_gru(imu)
        logits = self.parameter_head(self.encoder.network(torch.cat((scalar, hidden[-1]), dim=1)))
        scale = 0.15 * torch.tanh(logits[:, 0])
        drift = 0.05 * torch.tanh(logits[:, 1])
        height = (1.0 + scale) * physics + drift * elapsed
        return height, scale, drift


def held_scalars(obs, native):
    """Recompute all features affected by pressure retention directly from each native event array."""
    result = native.copy()
    nretained = []
    for i,row in enumerate(obs.itertuples()):
        t, p, anomaly = (np.asarray(x) for x in (row.event_timestamp_s, row.event_pressure_pa, row.event_anomaly))
        ensure(np.all(np.diff(t)>0) and t[0]==row.window_start and t[-1]==row.window_end, "Native window endpoints")
        bins = np.floor((t-t[0])/(1/0.75)+1e-12)
        keep = np.unique(np.r_[0,np.where(bins[:-1] != bins[1:])[0],len(t)-1])
        t,p,anomaly = t[keep],p[keep],anomaly[keep]
        acceleration = np.diff(np.diff(p)/np.diff(t)) if len(t)>2 else np.zeros(1)
        logp = np.log(p/p[0])
        elapsed = row.duration
        nretained.append(len(t))
        result[i,[4,5,7,8,9,10,11,12,13,14,15]] = (
            acceleration.mean(),acceleration.std(),len(t),len(t)/elapsed,logp.mean(),logp.std(),
            np.ptp(logp),anomaly.mean(),1.,np.clip((t[-1]-t[0])/elapsed,0.,1.),0.75)
    return result,np.array(nretained)


def normalization(x, norm, scalar):
    if scalar:
        mean,scale = norm["scalar_mean"],norm["scalar_std"]
    else:
        mean,scale = norm["mean"],norm["std_for_transform"]
    x = (x - np.asarray(mean,np.float32))/np.asarray(scale,np.float32)
    if not scalar:
        x[...,np.asarray(norm["sigma_below_1e-6"], bool)] = 0.0
    ensure(np.isfinite(x).all(), "Invalid normalized replay inputs")
    return x


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--repo",type=Path,required=True)
    ap.add_argument("--work",type=Path,required=True)
    ap.add_argument("--receipt",type=Path,required=True)
    args = ap.parse_args()
    repo,work=args.repo.resolve(),args.work.resolve()
    results = work/"results"
    blind_path = results/"blind_paired_predictions.parquet"
    seal = read(results/"blind_receipt.json")
    frozen = read(results/"freeze.json")
    ensure(sha(blind_path)==seal["blind_sha256"] and sha(results/"freeze.json")==seal["freeze_sha256"],"Blind inventory hashes")
    blind=pd.read_parquet(blind_path)
    ensure("reference_m" not in blind and len(blind)==3257*3 and blind.window_id.nunique()==3257,
           "Unexpected blind evaluation inventory")
    ready_root = repo/"experiments/mst_cnn_holdout_20261206/work/inputs"
    inventory=read(ready_root/"ready.json")
    for name in ("observations.parquet","scalar.npy","imu.npy"):
        ensure(sha(ready_root/name)==inventory["files_sha256"][name],"Archived input hash "+name)
    meta=pd.read_parquet(ready_root/"observations.parquet",
                         columns=["sequence_id","window_id","window_start","window_end","duration","delta_h_physics",
                                  "event_timestamp_s","event_pressure_pa","event_anomaly"])
    ensure(meta.window_id.is_unique,"Unexpected window aliases")
    meta=meta.assign(array_index=np.arange(len(meta))).set_index("window_id")
    cached_scalar=np.load(ready_root/"scalar.npy",mmap_mode="r")
    cached_imu=np.load(ready_root/"imu.npy",mmap_mode="r")
    splits=yaml.safe_load((repo/"splits/advio_grouped_cv.yaml").read_text())["folds"]
    torch.set_num_threads(1)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    ensure(torch.cuda.is_available(),"CUDA device required for GPU replay")
    details=[]
    tolerance=2e-5
    for entry,split in zip(frozen["folds"],splits):
        fold=entry["number"]
        group=blind[blind.fold.eq(fold) & blind.seed.eq(260730)].sort_values(["sequence_id","window_id"])
        rows=meta.loc[group.window_id]
        ensure(set(group.sequence_id)==set(split["test_groups"]),"Outer sequence coverage")
        for column in ["sequence_id","window_start","window_end","duration","delta_h_physics"]:
            ensure(np.array_equal(rows[column].values,group[column].values),"Metadata "+column)
        index=rows.array_index.to_numpy()
        native=cached_scalar[index,0]
        thinner,nkeep=held_scalars(rows,native)
        ensure(np.array_equal(nkeep,group.events_unseen) and np.array_equal(native[:,7],group.events_native),"Retention counts")
        snorm_path=work/"cache/dev"/f"fold_{fold}/training_normalizer.json"
        inorm_path=repo/f"experiments/tian2026_cnn_bilstm_cross_dataset/normalization/fold{fold}.json"
        ensure(sha(snorm_path)==entry["scalar_normalizer_sha256"] and sha(inorm_path)==entry["imu_normalizer_sha256"],"Normalizer hash")
        snorm,inorm=read(snorm_path),read(inorm_path)
        gpu=lambda x: torch.as_tensor(np.ascontiguousarray(x,dtype=np.float32),device="cuda")
        imu=gpu(normalization(cached_imu[index],inorm,False))
        scalars=[gpu(normalization(x,snorm,True)) for x in [native,thinner]]
        phys=gpu(rows.delta_h_physics.to_numpy()); elapsed=gpu(rows.duration.to_numpy())
        ensure({r["seed"] for r in entry["runs"]}=={260730,20260731,314159},"Training seeds")
        for run in entry["runs"]:
            seed=run["seed"]
            recorded=blind[blind.fold.eq(fold) & blind.seed.eq(seed)].set_index("window_id").loc[rows.index]
            checkpoint=work/"checkpoints/focused_full/ppn_affine"/entry["id"]/f"seed_{seed}/L0/best_checkpoint.pt"
            ensure(sha(checkpoint)==run["checkpoint_sha256"], "Frozen checkpoint hash")
            info=torch.load(checkpoint,map_location="cpu",weights_only=False)
            weights=info["model_state"]
            fit=ReplayModel()
            ensure(sum(v.numel() for v in fit.parameters())==7682 and
                   set(weights)-set(fit.state_dict())=={"variance_head.weight","variance_head.bias"},"Estimator architecture")
            fit.load_state_dict({k:weights[k] for k in fit.state_dict()},strict=True)
            fit=fit.cuda().eval()
            with torch.inference_mode():
                for view,scalar in zip(["native","unseen"],scalars):
                    batches=[]
                    for start in range(0,len(rows),128):
                        sl=slice(start,start+128)
                        batches.append(torch.stack(fit(scalar[sl],imu[sl],phys[sl],elapsed[sl]),dim=-1).cpu().numpy())
                    predictions=np.concatenate(batches)
                    columns=[f"gru_{view}_{name}" for name in ["m","scale_delta","drift_rate_mps"]]
                    error=np.abs(predictions.astype(float)-recorded[columns].to_numpy(float))
                    details.append({"fold":fold,"seed":seed,"view":view,"windows":len(rows),
                                    "max_error_m":float(error[:,0].max()),
                                    "max_scale_difference":float(error[:,1].max()),
                                    "max_drift_difference_mps":float(error[:,2].max())})
                    ensure(np.isfinite(error).all() and error.max()<tolerance,f"Independent GPU prediction differs: {details[-1]}")
    count=sum(r["windows"] for r in details)
    ensure(count==3257*3*2 and len(details)==30,"Incomplete replay")
    receipt={"verified":True,"height_predictions":count,"scale_coefficients":count,"drift_coefficients":count,
             "height_max_difference_m":max(r["max_error_m"] for r in details),
             "scale_max_difference":max(r["max_scale_difference"] for r in details),
             "drift_max_difference_mps":max(r["max_drift_difference_mps"] for r in details),
             "raw_inputs_source":str(ready_root),"replay_sha256":sha(Path(__file__)),"torch":str(torch.__version__),
             "comparison_tolerance":tolerance,"blind_prediction_sha256":sha(blind_path),
             "outer_reference_read":False,"device":torch.cuda.get_device_name(),
             "details":details}
    temp=args.receipt.with_suffix(".tmp");temp.write_text(json.dumps(receipt,indent=2,allow_nan=False)+"\n");os.replace(temp,args.receipt)
    print(json.dumps({k:v for k,v in receipt.items() if k!="details"},indent=2))


if __name__=="__main__":
    main()

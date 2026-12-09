#!/usr/bin/env python3
"""Raw-input Monte Carlo propagation through the frozen three-seed PPN ensemble.

Pressure is perturbed on each sequence's native event process with the locked
AR(1) model. IMU is perturbed on a 100-Hz common device-time grid with the
locked 6x6 covariance; all window means, standard deviations, and RMS values
are then recomputed from the perturbed raw streams before normalization and
neural inference. No reference value is loaded.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

from gum_common import CACHE, G, HERE, R_D, T_0, UPGRADE, hypsometric, load_native_outer_windows, read_json, sensor, sha256

sys.path.insert(0, str(UPGRADE / "scripts"))
from models import build_model  # noqa: E402

DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
M = int(os.environ.get("GUM_MC_SAMPLES", "10000"))
BATCH = int(os.environ.get("GUM_DRAW_BATCH", "500"))
SOURCES = ("pressure_only", "imu_only", "all_included")


def load_models(fold: int):
    frozen = yaml.safe_load((UPGRADE / "frozen_final_config.yaml").read_text())
    models, normalizer = [], None
    fold_id = f"advio_outer_{fold}"
    for seed in frozen["seeds"]:
        path = UPGRADE / f"checkpoints/focused_full/ppn_affine/{fold_id}/seed_{seed}/L0/best_checkpoint.pt"
        if sha256(path) != frozen["checkpoint_sha256"][fold_id][str(seed)]:
            raise RuntimeError("checkpoint hash mismatch")
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        provenance = checkpoint["provenance"]
        model = build_model(
            provenance["model_spec"], scalar_dim=34, event_dim=19,
            bound_m=float(provenance["source_training_bound_m"]),
            ppn_config={"scale_limit": .15, "drift_rate_limit_mps": .05,
                        "teff_log_limit": .10, "reference_temperature_k": T_0},
            force_linear_head=False,
        )
        model.load_state_dict(checkpoint["model_state"])
        model.to(DEVICE).eval()
        models.append(model)
        if normalizer is None:
            normalizer = checkpoint["normalizer"]
        elif checkpoint["normalizer"]["state_hash"] != normalizer["state_hash"]:
            raise RuntimeError("seed normalizers differ")
    beta = float(frozen["fold_calibration"][fold_id]["physics_anchor"]["beta"])
    return models, normalizer, beta


def full_pressure(windows: pd.DataFrame):
    pairs = {}
    for row in windows.itertuples(index=False):
        for t, p in zip(row.event_timestamp_s, row.event_pressure_pa):
            old = pairs.setdefault(float(t), float(p))
            if not np.isclose(old, p, atol=1e-6):
                raise RuntimeError("pressure reconstruction conflict")
    times = np.array(sorted(pairs), float)
    pressure = np.array([pairs[t] for t in times], np.float32)
    max_len = max(len(x) for x in windows.event_timestamp_s)
    indexes = np.zeros((len(windows), max_len), np.int64)
    mask = np.zeros((len(windows), max_len), bool)
    timestamp = np.zeros((len(windows), max_len), np.float32)
    anomaly = np.zeros((len(windows), max_len), np.float32)
    for i, row in enumerate(windows.itertuples(index=False)):
        n = len(row.event_timestamp_s)
        idx = np.searchsorted(times, np.asarray(row.event_timestamp_s, float))
        if not np.allclose(times[idx], row.event_timestamp_s, atol=1e-9):
            raise RuntimeError("window pressure mapping failed")
        indexes[i, :n] = idx; mask[i, :n] = True
        timestamp[i, :n] = row.event_timestamp_s
        anomaly[i, :n] = np.asarray(row.event_anomaly, float)
    return times, pressure, indexes, mask, timestamp, anomaly


def nominal_imu_stats(data, windows):
    t, values, valid = data["timestamp_s"], data["values"], data["valid"]
    output = np.zeros((len(windows), 18), np.float32)
    bounds = {}
    for offset, channel in ((0, 0), (3, 3)):
        keep = valid[:, channel]
        tt, xx = t[keep], values[keep, offset:offset+3].astype(np.float32)
        left = np.searchsorted(tt, windows.window_start.to_numpy(float), side="right")
        right = np.searchsorted(tt, windows.window_end.to_numpy(float), side="right")
        count = np.maximum(right-left, 1)[:,None]
        ps = np.vstack([np.zeros((1,3)), np.cumsum(xx,axis=0,dtype=np.float64)])
        pq = np.vstack([np.zeros((1,3)), np.cumsum(xx*xx,axis=0,dtype=np.float64)])
        total, square = ps[right]-ps[left], pq[right]-pq[left]
        mean = total/count; second=square/count
        output[:, offset:offset+3]=mean
        output[:, 6+offset:9+offset]=np.sqrt(np.maximum(second-mean*mean,0))
        output[:, 12+offset:15+offset]=np.sqrt(np.maximum(second,0))
        bounds[offset]=(tt,xx,left,right)
    return output,bounds


def raw_imu_draws(data, windows, covariance, draw_count, generator):
    nominal,bounds=nominal_imu_stats(data,windows)
    all_t=data["timestamp_s"]
    origin=float(all_t.min()); grid_len=int(np.ceil((all_t.max()-origin)*100))+2
    chol=torch.linalg.cholesky(torch.tensor(covariance,dtype=torch.float32,device=DEVICE))
    z=torch.randn((draw_count,grid_len,6),generator=generator,device=DEVICE)
    eps=z@chol.T
    pieces=[]
    for offset in (0,3):
        tt,xx,left,right=bounds[offset]
        grid=np.clip(np.rint((tt-origin)*100).astype(np.int64),0,grid_len-1)
        y=torch.tensor(xx,device=DEVICE)[None,:,:]+eps[:,torch.tensor(grid,device=DEVICE),offset:offset+3]
        ps=torch.cat([torch.zeros((draw_count,1,3),device=DEVICE),torch.cumsum(y,1)],1)
        pq=torch.cat([torch.zeros((draw_count,1,3),device=DEVICE),torch.cumsum(y*y,1)],1)
        li=torch.tensor(left,device=DEVICE); ri=torch.tensor(right,device=DEVICE)
        count=torch.clamp(ri-li,min=1).to(torch.float32)[None,:,None]
        total=ps[:,ri,:]-ps[:,li,:]; square=pq[:,ri,:]-pq[:,li,:]
        mean=total/count; second=square/count
        pieces.append((mean,torch.sqrt(torch.clamp(second-mean*mean,min=0)),torch.sqrt(torch.clamp(second,min=0))))
    return torch.cat([pieces[0][0],pieces[1][0],pieces[0][1],pieces[1][1],pieces[0][2],pieces[1][2]],2), nominal


def ar1(draw_count,n,sigma,rho,generator):
    z=torch.randn((draw_count,n),generator=generator,device=DEVICE)
    e=torch.empty_like(z);e[:,0]=sigma*z[:,0]
    scale=sigma*np.sqrt(max(1-rho*rho,0))
    for j in range(1,n): e[:,j]=rho*e[:,j-1]+scale*z[:,j]
    return e


def pressure_features(pressure,timestamp,mask,duration,anomaly):
    # pressure: draws x windows x padded events
    m=torch.tensor(mask,device=DEVICE); t=torch.tensor(timestamp,device=DEVICE)
    counts=m.sum(1); last=counts-1; ar=torch.arange(len(mask),device=DEVICE)
    p0=pressure[:,:,0]; pend=pressure[ar[None,:],ar[None,:],last[None,:]] if False else pressure[:,ar,last]
    dt=torch.zeros_like(pressure);dp=torch.zeros_like(pressure)
    dt[:,:,1:]=t[:,1:]-t[:,:-1];dp[:,:,1:]=pressure[:,:,1:]-pressure[:,:,:-1]
    rate=torch.where(dt>0,dp/dt,torch.zeros_like(dp))
    rel=torch.log(pressure/p0[:,:,None])
    valid=m[None,:,:]
    def meanstd(x,vm):
        c=vm.sum(2).clamp(min=1);mean=(x*vm).sum(2)/c
        var=((x-mean[:,:,None])**2*vm).sum(2)/c
        return mean,torch.sqrt(torch.clamp(var,min=0))
    relmean,relstd=meanstd(rel,valid)
    relmax=torch.where(valid,rel,torch.tensor(-1e30,device=DEVICE)).amax(2)
    relmin=torch.where(valid,rel,torch.tensor(1e30,device=DEVICE)).amin(2)
    curv=rate[:,:,2:]-rate[:,:,1:-1]; cmask=m[:,2:][None,:,:]
    cmean,cstd=meanstd(curv,cmask)
    physics=-(R_D*T_0/G)*torch.log(pend/p0)
    logratio=torch.log(pend/p0)
    dur=torch.tensor(duration,dtype=torch.float32,device=DEVICE)[None,:].expand(len(pressure),-1)
    count=counts.to(torch.float32)[None,:].expand(len(pressure),-1)
    coverage=((t[ar,last]-t[:,0])/torch.tensor(duration,device=DEVICE)).clamp(0,1)[None,:].expand(len(pressure),-1)
    anom=torch.tensor(anomaly,device=DEVICE); anomfrac=(anom*m).sum(1)/counts.clamp(min=1)
    fixed=[dur,count,count/dur,anomfrac[None,:].expand(len(pressure),-1),torch.ones_like(dur),coverage,-torch.ones_like(dur)]
    features=torch.stack([physics,logratio,(pend-p0)/10,(pend-p0)/dur,cmean,cstd,*fixed[:3],relmean,relstd,relmax-relmin,*fixed[3:]],2)
    return features,physics


def forward_ensemble(models,normalizer,beta,features,physics,duration):
    mean=torch.tensor(normalizer["scalar_mean"],dtype=torch.float32,device=DEVICE)
    std=torch.tensor(normalizer["scalar_std"],dtype=torch.float32,device=DEVICE)
    x=((features-mean)/std).reshape(-1,34)
    p=physics.reshape(-1);d=torch.tensor(duration,device=DEVICE)[None,:].expand(len(features),-1).reshape(-1)
    dummy=torch.zeros((len(x),1,19),device=DEVICE);mask=torch.ones((len(x),1),dtype=torch.bool,device=DEVICE)
    outputs=[]
    with torch.inference_mode():
        for model in models:
            raw=model(x,dummy,mask,p,d).prediction
            outputs.append(p+beta*(raw-p))
    return torch.stack(outputs).mean(0).reshape(len(features),-1)


def nominal_scalar(windows,imu,temperature=T_0):
    rows=[]
    for i,row in enumerate(windows.itertuples(index=False)):
        p=np.asarray(row.event_pressure_pa,float);t=np.asarray(row.event_timestamp_s,float)
        dt=np.r_[0,np.diff(t)];dp=np.r_[0,np.diff(p)];rate=np.divide(dp,dt,out=np.zeros_like(dp),where=dt>0)
        curv=np.diff(rate[1:]) if len(rate)>2 else np.zeros(1);rel=np.log(p/p[0]);dur=float(row.duration)
        rows.append(np.r_[hypsometric(p[0],p[-1],temperature),np.log(p[-1]/p[0]),(p[-1]-p[0])/10,(p[-1]-p[0])/dur,
            np.mean(curv),np.std(curv),dur,len(p),len(p)/dur,np.mean(rel),np.std(rel),np.ptp(rel),np.mean(row.event_anomaly),1.0,
            min(1,max(0,(t[-1]-t[0])/dur)),-1.0,imu[i]])
    return np.asarray(rows,np.float32)


def main() -> int:
    protocol=yaml.safe_load((HERE/"gum_uncertainty_protocol.yaml").read_text())
    params=protocol["fold_parameters"]; windows=load_native_outer_windows()
    result=[];convergence=[];temperature=[]
    base_seed=int(protocol["monte_carlo"]["seed"])
    limit = int(os.environ.get("GUM_LIMIT_SEQUENCES", "0"))
    completed_sequences = 0
    for (fold,sequence),frame in windows.groupby(["fold_index","sequence_id"],sort=True):
        frame=frame.reset_index(drop=True);models,norm,beta=load_models(int(fold));data=sensor(sequence)
        nominal_imu,bounds=nominal_imu_stats(data,frame)
        _,pfull,pindex,pmask,ptime,anom=full_pressure(frame)
        sigma=float(params[str(fold)]["pressure_sigma_pa"]);rho=float(params[str(fold)]["pressure_ar1_rho_per_native_event"])
        cov=np.asarray(params[str(fold)]["imu_covariance"],float)
        nominal=nominal_scalar(frame,nominal_imu)
        nf=torch.tensor(nominal,device=DEVICE)[None,:,:]
        np_ph=torch.tensor(nominal[:,0],device=DEVICE)[None,:]
        nominal_output=forward_ensemble(models,norm,beta,nf,np_ph,frame.duration.to_numpy(np.float32))[0].cpu().numpy()
        for temp in (T_0-1,T_0+1):
            sf=nominal_scalar(frame,nominal_imu,temp);ph=torch.tensor(sf[:,0],device=DEVICE)[None,:]
            out=forward_ensemble(models,norm,beta,torch.tensor(sf,device=DEVICE)[None,:,:],ph,frame.duration.to_numpy(np.float32))[0].cpu().numpy()
            temperature.append(pd.DataFrame({"window_id":frame.window_id,"temperature_k":temp,"output_m":out}))
        outputs={s:np.empty((len(frame),M),np.float32) for s in SOURCES}
        gen=torch.Generator(device=DEVICE);gen.manual_seed(base_seed+int(fold)*100+int(sequence[-2:]))
        for start in range(0,M,BATCH):
            b=min(BATCH,M-start)
            imu_draw,_=raw_imu_draws(data,frame,cov,b,gen)
            pe=ar1(b,len(pfull),sigma,rho,gen)
            pressure_sequence_draws=torch.tensor(pfull,device=DEVICE)[None,:]+pe
            idx=torch.tensor(pindex,device=DEVICE);pressure=pressure_sequence_draws[:,idx]
            pf,physics=pressure_features(pressure,ptime,pmask,frame.duration.to_numpy(np.float32),anom)
            base=torch.tensor(nominal,device=DEVICE)[None,:,:].expand(b,-1,-1).clone()
            ponly=base.clone();ponly[:,:,:16]=pf
            ionly=base.clone();ionly[:,:,16:]=imu_draw
            both=pf.new_empty((b,len(frame),34));both[:,:,:16]=pf;both[:,:,16:]=imu_draw
            for source,feat,phy in (("pressure_only",ponly,physics),("imu_only",ionly,np_ph.expand(b,-1)),("all_included",both,physics)):
                outputs[source][:,start:start+b]=forward_ensemble(models,norm,beta,feat,phy,frame.duration.to_numpy(np.float32)).T.cpu().numpy()
        for source,values in outputs.items():
            for i,row in frame.iterrows():
                v=values[i];nom=float(nominal_output[i])
                result.append({"window_id":row.window_id,"sequence_id":sequence,"fold_index":int(fold),"horizon_s":float(row.requested_duration_s),
                    "source":source,"nominal_output_m":nom,"mc_mean_m":float(v.mean()),"mc_bias_m":float(v.mean()-nom),"u_in_m":float(v.std(ddof=1)),
                    "q025_m":float(np.quantile(v,.025)),"q975_m":float(np.quantile(v,.975)),"mc_samples":M,"seed_mode":"fixed_three_checkpoint_ensemble"})
            # deterministic three-window/fold/horizon subset convergence
            for horizon,group in frame.groupby("requested_duration_s"):
                for i in group.index[:3]:
                    for n in (2000,5000,10000):
                        v=values[i,:n]
                        convergence.append({"window_id":frame.loc[i,"window_id"],"fold_index":int(fold),"horizon_s":float(horizon),"source":source,"mc_samples":n,
                            "u_in_m":float(v.std(ddof=1)),"q025_m":float(np.quantile(v,.025)),"q975_m":float(np.quantile(v,.975))})
        print(f"completed fold={fold} sequence={sequence} windows={len(frame)} device={DEVICE}",flush=True)
        completed_sequences += 1
        if limit and completed_sequences >= limit:
            break
    pd.DataFrame(result).to_parquet(HERE/"ppn_uncertainty_per_window.parquet",index=False)
    pd.DataFrame(convergence).drop_duplicates(["window_id","source","mc_samples"]).to_csv(HERE/"mc_convergence_raw.csv",index=False)
    temp=pd.concat(temperature,ignore_index=True).pivot(index="window_id",columns="temperature_k",values="output_m")
    temp["c_T_ppn_m_per_K"]=(temp[T_0+1]-temp[T_0-1])/2
    temp[["c_T_ppn_m_per_K"]].reset_index().to_csv(HERE/"ppn_temperature_sensitivity.csv",index=False)
    return 0


if __name__=="__main__": raise SystemExit(main())

#!/usr/bin/env python3
"""CPU replay of all native and 0.75-Hz B forecasts with independent scalar reconstruction and test masking.
Uses local native-only prepared IMU/feature cache and archived CNN architecture. Never opens test references.
"""
import argparse
import hashlib
import json
from pathlib import Path
import os
import sys
import numpy as np
import pandas as pd
import torch
from torch import nn
from datetime import datetime,timezone

def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def ensure(x,msg):
    if not x: raise ValueError(msg)
def array(x):return np.array(x,dtype=np.float32)
def corrected_scalar(r,native):
    t=np.asarray(r.event_timestamp_s,dtype=float);p=np.asarray(r.event_pressure_pa,dtype=float);f=np.asarray(r.event_anomaly,dtype=bool)
    bins=np.floor((t-t[0])*.75+1e-12); ii=np.unique(np.r_[0,np.flatnonzero(np.diff(bins)),len(t)-1])
    t,p,f=t[ii],p[ii],f[ii]; z=native.copy(); cur=np.diff(np.diff(p)/np.diff(t)) if len(t)>2 else np.zeros(1);lp=np.log(p/p[0])
    z[[4,5,7,8,9,10,11,12,13,14,15]]=[cur.mean(),cur.std(),len(t),len(t)/(r.window_end-r.window_start),
                  lp.mean(),lp.std(),np.ptp(lp),f.mean(),1.,(t[-1]-t[0])/(r.window_end-r.window_start),.75]
    return z,len(t)
def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--package',required=True,type=Path);ap.add_argument('--inputs',required=True,type=Path)
    ap.add_argument('--cnn',required=True,type=Path);ap.add_argument('--receipt',required=True,type=Path)
    ap.add_argument('--work-layout',action='store_true',help='package points to original work folder with runs/ and inputs/');ap.add_argument('--device',choices=['cuda','cpu'],default='cpu'); ap.add_argument('--threads',type=int,default=2);a=ap.parse_args(); package=a.package;inputs=a.inputs
    torch.set_num_threads(a.threads);torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False
    audit=package/('inputs' if a.work_layout else 'audit'); mods=package/('runs' if a.work_layout else 'checkpoints')
    sys.path.insert(0,str(a.cnn/'src'))
    from model_tian2026_cnn_bilstm import Tian2026CNNBiLSTMCF
    class Net(Tian2026CNNBiLSTMCF):
        def __init__(self):
            super().__init__()
            self.head[0]=nn.Linear(162,256)
        def forward(self,ordered,s):
            enc=torch.cat([b(ordered.permute(0,2,1)) for b in [self.branch3,self.branch5,self.branch7]],dim=1)
            _,(h,_)=self.bilstm(self.conv_dropout(enc).permute(0,2,1))
            return self.head(torch.cat([h[-2],h[-1],s],dim=1))[:,0]
    seal=read(package/'results/blind_receipt.json');bp=package/'results/blind_paired_predictions.parquet'
    ensure(sha(bp)==seal['blind_sha256'] and seal['freeze_sha256']==sha(package/'results/freeze.json'),'blind/seal hash')
    pred=pd.read_parquet(bp).set_index(['fold','seed','window_id']).sort_index(); digest=read(package/'results/freeze.json')
    ready=read(inputs/'ready.json');sealed_ready=read(audit/'ready.json');cache=inputs/'observations.parquet'
    for n in ['scalar.npy','imu.npy']:ensure(ready['files_sha256'][n]==sealed_ready['files_sha256'][n],'local numeric inputs differed: '+n)
    for n in ['scalar.npy','imu.npy','observations.parquet']:ensure(sha(inputs/n)==ready['files_sha256'][n],n)
    df=pd.read_parquet(cache).assign(row=lambda d:np.arange(len(d))).set_index('window_id')
    X=np.load(inputs/'scalar.npy',mmap_mode='r'); U=np.load(inputs/'imu.npy',mmap_mode='r')
    details=[]
    for g in digest['folds']:
        f=g['fold'];group=pred.loc[(f,260730)].sort_values(['sequence_id','window_id'])
        obs=df.loc[group.index];ensure(np.array_equal(obs.window_start,group.window_start) and np.array_equal(obs.window_end,group.window_end),'different physical interval');idx=obs.row.to_numpy();sn=audit/f'fold_{f}/training_normalizer.json'; norm=read(sn)
        ensure(sha(sn)==g['normalizer_sha256'],'scaler hash'); mask=np.asarray(norm['scalar_mask'],dtype=bool)
        ip=a.cnn/f'normalization/fold{f}.json';im=read(ip);ensure(sha(ip)==g['imu_normalizer_sha256'],'IMU normalization changed')
        native=np.asarray(X[idx,0]);s2=[corrected_scalar(r,z) for r,z in zip(obs.itertuples(),native)];held=np.stack([z for z,_ in s2])
        ensure(np.array_equal([len(r) for r in obs.event_timestamp_s],group.events_native) and np.array_equal([n for _,n in s2],group.events_unseen),'retention count mismatch')
        def to_input(z):
            v=np.zeros_like(z);v[:,~mask]=(z[:,~mask]-array(norm['scalar_mean'])[~mask])/array(norm['scalar_std'])[~mask]
            ensure(np.isfinite(v).all() and not v[:,mask].any(),'inactive inputs or numerical range')
            return torch.tensor(v,device=a.device)
        sc=list(map(to_input,[native,held]))
        v=(U[idx]-array(im['mean']))/array(im['std_for_transform']); v[:,:,np.asarray(im['sigma_below_1e-6'],dtype=bool)]=0.
        imu=torch.tensor(v,device=a.device)
        physics=obs.delta_h_physics.to_numpy(dtype=np.float32)
        ensure(np.array_equal(group.delta_h_physics.to_numpy(),obs.delta_h_physics.to_numpy()),'fixed formula differs')
        for run in g['runs']:
            seed=run['seed'];ref=pred.loc[(f,seed)].loc[obs.index]
            ch=mods/f'fold{f}_seed{seed}/best.pt';ensure(sha(ch)==run['checkpoint_sha256'],'checkpoint hash')
            model=Net().to(a.device); model.load_state_dict(torch.load(ch,map_location=a.device,weights_only=True));model.eval()
            with torch.inference_mode():
                for view,scalar in zip(('native','unseen'),sc):
                    x=np.concatenate([model(imu[i:i+128],scalar[i:i+128]).cpu().numpy() for i in range(0,len(imu),128)])+physics
                    d=np.abs(x-ref['b_'+view+'_m'].to_numpy());mx=float(np.max(d))
                    ensure(np.isfinite(d).all(),'Non-finite replay');
                    if a.device=='cuda':ensure(mx<2e-5,f'GPU same-device forecast differed by {mx} m')
                    details.append(dict(fold=f,seed=seed,view=view,n=len(d),max_abs_m=mx,mean_abs_m=float(d.mean())))
    maximum=max(d['max_abs_m'] for d in details);receipt=dict(verified=maximum<2e-5,original_0p02mm_pointwise_tolerance_passed=maximum<2e-5,created_utc=datetime.now(timezone.utc).isoformat(),source_sha256=sha(Path(__file__)),
        original_pointwise_tolerance_m=2e-5,device=a.device,torch_version=torch.__version__,n_values_verified=sum(d['n'] for d in details),
        max_abs_vs_archive_m=maximum,mean_abs_vs_archive_m=float(sum(d['n']*d['mean_abs_m'] for d in details)/sum(d['n'] for d in details)),scope='Separate native and held-rule inference using archived model weights, independent scalar reconstruction and mask implementation, same unmodified ordered IMU records. No reference labels opened.',details=details)
    ensure(receipt['n_values_verified']==3257*3*2,'expected all 19542 predictions')
    tmp=a.receipt.with_suffix('.tmp');tmp.write_text(json.dumps(receipt,indent=2,allow_nan=False)+'\n');os.replace(tmp,a.receipt)
    print(a.device,'replayed',receipt['n_values_verified'],'values; max abs (m):',maximum,'strict pass:',receipt['verified'])
if __name__=='__main__':main()

"""Replay the archived original evaluator on GPU; compare predictions without using reference heights."""
import os, json, sys
from pathlib import Path
import pandas as pd, numpy as np, torch
import native_eval as E
from native_train import configure
here=Path(__file__).resolve().parent; repo=here.parents[1];work=here/'work'
fair, cnn=configure(repo)
torch.backends.cudnn.benchmark=False
torch.backends.cudnn.deterministic=True
torch.set_num_threads(1)
freeze=E.read_json(work/'results/freeze.json')
old=pd.read_parquet(work/'results/blind_paired_predictions.parquet').set_index(E.KSEED).sort_index()
new=E.blind_predict(repo,cnn,work,fair,torch.device('cuda'),fair.get_folds(repo),freeze).set_index(E.KSEED).sort_index()
assert new.index.equals(old.index)
absdiff=np.abs(old[['b_native_m','b_unseen_m']].to_numpy(np.float64)-new[['b_native_m','b_unseen_m']].to_numpy(np.float64))
r={'new_independent_process':True,'reuses_original_evaluation_code':True,'n_compared':int(absdiff.size),'maximum_absolute_difference_m':float(absdiff.max()),'mean_absolute_difference_m':float(absdiff.mean()),'bit_identical':bool((absdiff==0.).all()),'torch':str(torch.__version__),'device':torch.cuda.get_device_name(),'predictions_sha256':E.digest(work/'results/blind_paired_predictions.parquet')}
print(json.dumps(r));assert absdiff.max()<2e-5
(work/'results/original_evaluator_replay.json').write_text(json.dumps(r,indent=2)+'\n')

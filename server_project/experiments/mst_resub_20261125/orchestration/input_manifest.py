"""Record the archived code, configuration and data products used by this run."""
from pathlib import Path
from datetime import datetime,timezone
import hashlib,json,platform,subprocess
import torch,pyarrow,pandas,numpy
root=Path(__file__).resolve().parents[1];repo=root.parents[1];acc=repo/'experiments/accuracy_upgrade';cnn=repo/'experiments/tian2026_cnn_bilstm_cross_dataset'
paths=[repo/'splits/advio_grouped_cv.yaml',acc/'configs/base.yaml',acc/'frozen_final_config.yaml',acc/'accuracy_upgrade_per_sequence.csv',acc/'accuracy_upgrade_statistics.json',acc/'results/final_locked/fusion_per_sequence.csv',acc/'results/final_locked/advio_predictions_evaluated.parquet',cnn/'baseline_protocol.yaml',cnn/'results/advio_outer_test_predictions.csv'];
for folder,glob in [(acc/'scripts','*.py'),(cnn/'src','*.py'),(cnn/'normalization','*.json'),(acc/'cache/dev','**/*.parquet'),(acc/'cache/dev','**/training_normalizer.json'),(acc/'cache/final_locked','fold_*/*.parquet'),(acc/'cache/sensors','advio*.npz'),(acc/'checkpoints/focused_full/ppn_affine','**/best_checkpoint.pt')]:paths.extend(folder.glob(glob))
def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):h.update(block)
    return h.hexdigest()
manifest={'created_utc':datetime.now(timezone.utc).isoformat(),'python':platform.python_version(),'torch':torch.__version__,'cuda':torch.version.cuda,'gpu':torch.cuda.get_device_name(),'pyarrow':pyarrow.__version__,'pandas':pandas.__version__,'numpy':numpy.__version__,'repository_commit':subprocess.check_output(['git','-C',str(repo),'rev-parse','HEAD'],text=True).strip(),'input_sha256':{str(p.relative_to(repo)):sha(p) for p in sorted(set(paths))}}
p=root/'results/input_manifest.json';p.write_text(json.dumps(manifest,indent=2));print(len(manifest['input_sha256']),'files recorded')

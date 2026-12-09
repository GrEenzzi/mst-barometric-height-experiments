"""Fit one predeclared temporal PPN-Affine, reusing the frozen PPN optimizer and physical-window sampler."""
import argparse
import contextlib
import fcntl
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from unittest.mock import patch

import torch

SEEDS = (260730, 20260731, 314159)
FIXED_VIEWS = ("native", "causal_0p5hz", "causal_0p25hz")
TRAIN_VIEWS = (*FIXED_VIEWS, "random_thinning")
EXPECTED_TRAINER = "228c238588aae00d76f652347080b565ea3320b831ed8c295b243a5708545cac"
EXPECTED_MODELS = "3bf1a2276676745e75b497fae9f18d0aba62e22c0199fe5ff917924183a86513"
EXPECTED_WINDOW_DATA = "5892568ac3a9be0959af774715507c6cfe7c9be8cd3b69a7762665420cd6e2c1"
EXPECTED_NORMS = (
    "fc2a423534a58a0c44490dc6932c49322cb8d472da132afc048a9984a937cf85",
    "eed557fc9d383474c0117c768f6e7130eea1d649a4ce5a39affb4ff5974e5bfe",
    "1c0b8fc6e732fbcd469ce456a80f6b87df3653efa40e1de802ac42b7b5a990b1",
    "95fee2ab24581b91d4cb8df1d957e6289c434473d261993eca0228269f61b7bd",
    "783d1a4eec9da7a79426fbcbc11ed4fc9f21e24bd729323d23145cd90e19f297",
)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest() if hasattr(hashlib, "file_digest") else hashlib.sha256(stream.read()).hexdigest()


def read(path):
    return json.loads(path.read_text())


def write(path, record):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(record, sort_keys=True, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


@contextlib.contextmanager
def locked(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        yield


def check_link(link, source):
    if not source.is_dir():
        raise FileNotFoundError(source)
    link.parent.mkdir(exist_ok=True, parents=True)
    if not link.exists():
        link.symlink_to(source)
    if link.resolve() != source.resolve():
        raise ValueError(f"Unexpected cache at {link}")


def setup_cache(repo, work, fold, data):
    source = repo / "experiments/mst_resub_20261125/results/unseen/cache/dev" / f"fold_{fold}"
    prep = read(source / "prepare.json")
    norm = read(source / "training_normalizer.json")
    if (tuple(prep["augmentation"]) != TRAIN_VIEWS or tuple(prep["stored_views"]) != FIXED_VIEWS
            or prep["normalizer_sha256"] != EXPECTED_NORMS[fold] or prep["fold"] != data["fold_id"]
            or digest(source / "training_normalizer.json") != EXPECTED_NORMS[fold]
            or set(norm["train_groups"]) != set(data["train_groups"])):
        raise ValueError("Inconsistent held-rule training normalizer or fold")
    for role in ("train", "validation"):
        if (set(prep[role]["groups"]) != set(data[role + "_groups"])
                or set(prep[role]["view_rows"]) != set(FIXED_VIEWS)):
            raise ValueError("Inconsistent archived training/validation split or views")
    with locked(work / "job_locks/cache.lock"):
        check_link(work / "cache/dev" / f"fold_{fold}", source)
        check_link(work / "cache/sensors", repo / "experiments/accuracy_upgrade/cache/sensors")
    return source


def train(repo, work, fold, seed):
    scripts = repo / "experiments/accuracy_upgrade/scripts"
    hashes = {k: digest(scripts/k) for k in ("train_window.py","models.py","window_data.py")}
    if tuple(hashes.values()) != (EXPECTED_TRAINER, EXPECTED_MODELS, EXPECTED_WINDOW_DATA):
        raise ValueError(f"Unexpected source experiment: {hashes}")
    sys.path.insert(0,str(scripts))
    import common
    import train_window as fitter
    import gru_ppn
    from imu_inputs import ImuBank
    config = common.load_config(scripts.parent/"configs/base.yaml")
    folds = common.load_folds(config)
    if tuple(config["seeds"]) != SEEDS or set(config["train_views"]) != set((*TRAIN_VIEWS,"causal_0p75hz")):
        raise ValueError("Unexpected model seeds or training policies")
    config["train_views"] = list(TRAIN_VIEWS)
    data = folds[fold]
    prep = setup_cache(repo,work,fold,data)
    root = work / "checkpoints/focused_full/ppn_affine" / data["fold_id"] / f"seed_{seed}" / "L0"
    finished = root / "gru_complete.json"
    ckpt = root / "best_checkpoint.pt"
    imu_norm = repo / "experiments/tian2026_cnn_bilstm_cross_dataset/normalization" / f"fold{fold}.json"
    with locked(work / "job_locks" / f"f{fold}_s{seed}.lock"):
        if finished.is_file():
            if read(finished)["checkpoint_sha256"] != digest(ckpt):
                raise ValueError("Existing training checkpoint changed")
            return
        if (work / "results/freeze.json").exists():
            raise RuntimeError("Model set has been frozen")
        if root.exists():
            root.rename(root.with_name(f"incomplete_{time.time_ns()}"))
        if not torch.cuda.is_available():
            raise RuntimeError("Requested GPU training but no CUDA device found")
        bank = ImuBank(repo, fold)
        old_collate = fitter.collate_windows
        def collate_with_imu(items):
            batch = old_collate(items)
            first, second = batch["view1"], batch["view2"]
            if first["window_id"] != second["window_id"]:
                raise ValueError("Paired pressure views refer to different physical IMU intervals")
            ordered = torch.from_numpy(bank.lookup(first["window_id"]))
            first["ordered_imu"] = second["ordered_imu"] = ordered
            return batch
        def forward_with_imu(model,batch):
            return model(batch["scalar"], batch["ordered_imu"], batch["physics"], batch["duration"])
        # Preserve the archive's model initialization seed, optimizer, minibatch ordering,
        # stochastic pressure thinning, chain composition, validation definition and early stop.
        argv = ["train_window.py","--stage","focused_full","--fold",str(fold),"--seed",str(seed),
                "--model","ppn_affine","--loss-set","L0","--low-memory","--device","cuda"]
        observed_epochs = []
        original_validate = fitter.validate
        def observed_validate(*args,**kwargs):
            result = original_validate(*args,**kwargs)
            observed_epochs.append(result[0]["rmse_16s_m"])
            print(json.dumps({"validation_pass":len(observed_epochs),"native_rmse_16s_m":observed_epochs[-1],
                              "time":time.time()}), flush=True)
            return result
        source = {**hashes, **{p.name:digest(p) for p in (Path(__file__),Path(gru_ppn.__file__),Path(sys.modules["imu_inputs"].__file__))}}
        with (patch.object(fitter,"EXPERIMENT_ROOT",work), patch.object(fitter,"load_config",lambda:config),
              patch.object(fitter,"git_commit",lambda:"source-sha256:"+EXPECTED_TRAINER),
              patch.object(fitter,"collate_windows",collate_with_imu),patch.object(fitter,"build_model",gru_ppn.build_model),
              patch.object(fitter,"forward",forward_with_imu),patch.object(fitter,"validate",observed_validate),
              patch.object(sys,"argv",argv)):
            if fitter.main() != 0:
                raise RuntimeError("Training did not complete")
        summary = read(root/"run_summary.json")
        if (summary["parameter_count"] != 7747 or summary["outer_test_sequences_loaded"] or summary["perfloc_loaded"]
                or summary["fold"] != data["fold_id"] or summary["seed"] != seed
                or summary["loss_set"] != "L0" or summary["native_only"] or summary["paired_training_views"]
                or set(summary["inner_training_sequences"]) != set(data["train_groups"])
                or set(summary["inner_validation_sequences"]) != set(data["validation_groups"])):
            raise ValueError("Invalid archived training result")
        # Include the explicit model definition in saved weights before computing the final digest.
        checkpoint = torch.load(ckpt,map_location="cpu",weights_only=False)
        extra = {"architecture":"PPN-Affine with chronological 120x6 IMU single-layer unidirectional GRU(6,8)",
                 "ppn_constants":config["ppn"],"count_estimation_path":7682,"parameter_count_including_variance":7747,
                 "training_views":list(TRAIN_VIEWS),"normalizer_views":list(FIXED_VIEWS),"checkpoint_selection_view":"native",
                 "checkpoint_criterion":"pooled native inner-validation 16-s RMSE",
                 "scalar_normalizer_sha256":EXPECTED_NORMS[fold],"imu_normalizer_sha256":digest(imu_norm),
                 "model_source_sha256":source,"beta":1}
        checkpoint["provenance"].update(extra)
        tmp = ckpt.with_suffix(".tmp")
        torch.save(checkpoint,tmp)
        tmp.replace(ckpt)
        summary.update(extra, checkpoint_sha256=digest(ckpt))
        write(root/"run_summary.json",summary)
        write(finished, {**extra,"fold":fold,"seed":seed,"checkpoint_sha256":summary["checkpoint_sha256"],
                         "native_validation_rmse_16s_m":summary["best_validation_rmse_16s_m"],
                         "best_epoch":summary["best_epoch"],"epochs_completed":summary["epochs_completed"],
                         "train_sequences":data["train_groups"],"validation_sequences":data["validation_groups"],
                         "outer_test_access":False,"perfloc_access":False,
                         "prepare_sha256":digest(prep/"prepare.json"), "split_sha256":config["frozen_split_sha256"],
                         "config_source_sha256":digest(scripts.parent/"configs/base.yaml"), "validation_prediction_sha256":summary["validation_prediction_sha256"]})
        print(json.dumps({"completed":str(finished),"epochs":summary["epochs_completed"],"best_epoch":summary["best_epoch"]}),flush=True)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo",type=Path,required=True)
    p.add_argument("--work",type=Path,required=True)
    p.add_argument("--fold",type=int,required=True,choices=range(5))
    p.add_argument("--seed",type=int,required=True,choices=SEEDS)
    a=p.parse_args()
    train(a.repo.resolve(),a.work.resolve(),a.fold,a.seed)

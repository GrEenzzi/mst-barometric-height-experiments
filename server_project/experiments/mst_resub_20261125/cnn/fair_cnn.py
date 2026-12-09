"""Input-matched CNN for the MST reviewer experiment. Train before running evaluate."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from torch import nn

VIEWS = ("native", "causal_0p75hz", "causal_0p5hz", "causal_0p25hz")
SEEDS = (260730, 20260731, 314159)
KEY = ["window_id", "sequence_id"]
OBS = ["window_start", "window_end", "duration", "delta_h_physics", "requested_duration_s",
       "train_stride_eligible", "event_timestamp_s", "event_pressure_pa", "event_anomaly"]
NATIVE = [("window_kind", "=", "duration"), ("sampling_view", "=", "native"), ("supported", "=", True)]


def digest(path):
    sha = hashlib.sha256()
    with Path(path).open("rb") as src:
        for block in iter(lambda: src.read(1024 * 1024), b""):
            sha.update(block)
    return sha.hexdigest()


def write_json(path, data):
    path = Path(path)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False))
    tmp.replace(path)


def get_folds(repo):
    path = repo / "splits/advio_grouped_cv.yaml"
    conf = yaml.safe_load((repo / "experiments/accuracy_upgrade/configs/base.yaml").read_text())
    if digest(path) != conf["frozen_split_sha256"]:
        raise ValueError("Unexpected split checksum")
    return yaml.safe_load(path.read_text())["folds"]


def prepare(repo, cnn, work):
    """Cache sensor-only inputs; split-specific labels are read separately."""
    cache = work / "inputs"
    cache.mkdir(parents=True, exist_ok=True)
    if (cache / "ready.json").exists():
        return
    base = repo / "experiments/accuracy_upgrade/cache"
    frames = [pd.read_parquet(path, columns=KEY + OBS, filters=NATIVE)
              for path in sorted((base / "dev").glob("fold_*/train_windows.parquet"))]
    meta = pd.concat(frames, ignore_index=True).drop_duplicates("window_id").sort_values("window_id").reset_index(drop=True)
    lookup = pd.read_parquet(base / "dev/deployment_feature_lookup.parquet",
                             columns=KEY + ["sampling_view", "scalar_feature_values"])
    scalar = np.stack([np.stack(meta[KEY].merge(lookup[lookup.sampling_view.eq(view)], on=KEY,
                                     how="left", validate="one_to_one").scalar_feature_values)
                       for view in VIEWS], axis=1).astype(np.float32)
    if scalar.shape != (len(meta), 4, 34) or not np.isfinite(scalar).all():
        raise ValueError("Missing or invalid PPN scalar inputs")
    if not np.allclose(scalar[:, :, 0], meta.delta_h_physics.to_numpy()[:, None], atol=2e-6):
        raise ValueError("Physical comparator mismatch")
    from dataset_interval_sequence import SensorStore, interval_sequence
    arr = cnn / "cache/advio_interval_sequences.npz"
    if arr.exists():
        rawmeta = pd.read_parquet(cnn / "cache/advio_interval_metadata.parquet",
                                  columns=KEY + ["cache_index", "window_start", "window_end"])
        idx = meta[KEY + ["window_start", "window_end"]].merge(rawmeta, on=KEY + ["window_start", "window_end"],
                              how="left", validate="one_to_one").cache_index
        if idx.isna().any():
            raise ValueError("Original CNN cache missing an interval; investigate support")
        with np.load(arr) as z:
            imu = z["sequences"][idx.to_numpy(np.int64)]
    else:
        store = SensorStore(base / "sensors")
        imu = np.empty((len(meta), 120, 6), dtype=np.float32)
        for row in meta.sort_values(["sequence_id", "window_start"]).itertuples():
            values, reason = interval_sequence(store, row.sequence_id, row.window_start, row.window_end)
            if values is None:
                raise ValueError(f"{row.window_id}: {reason}")
            imu[row.Index] = values
    if imu.shape != (len(meta), 120, 6) or not np.isfinite(imu).all():
        raise ValueError("Invalid IMU sequences")
    np.save(cache / "imu.npy", imu)
    np.save(cache / "scalar.npy", scalar)
    meta.to_parquet(cache / "observations.parquet", index=False)
    write_json(cache / "ready.json", {"windows": len(meta), "views": list(VIEWS),
                                      "label_columns_read": [], "scalar_shape": list(scalar.shape)})


def role_frame(repo, fold, role, meta):
    base = repo / "experiments/accuracy_upgrade/cache"
    roles = get_folds(repo)[fold]
    if role == "test":
        path = base / f"final_locked/fold_{fold}"
        frame = pd.read_parquet(path / "test_features.parquet", columns=KEY + ["window_start", "window_end", "delta_h_physics"],
                                filters=NATIVE + [("requested_duration_s", "=", 16.0)])
        labels = pd.read_parquet(path / "test_labels.parquet", columns=["window_id", "delta_h_reference"],
                                 filters=[("sampling_view", "=", "native")])
        frame = frame.merge(labels, on="window_id", how="left", validate="one_to_one")
    else:
        filters = NATIVE + ([("train_stride_eligible", "=", True)] if role == "train"
                            else [("requested_duration_s", "=", 16.0)])
        frame = pd.read_parquet(base / f"dev/fold_{fold}/{role}_windows.parquet",
                                columns=KEY + ["window_start", "window_end", "delta_h_physics", "delta_h_reference"], filters=filters)
    join = KEY + ["window_start", "window_end", "delta_h_physics"]
    frame = frame.merge(meta[join].reset_index(names="row"), on=join, how="left", validate="one_to_one")
    if frame.isna().any().any() or set(frame.sequence_id) != set(roles[f"{role}_groups"]):
        raise ValueError(f"{role} leakage or missing/mismatched endpoints")
    return frame.sort_values("window_id").reset_index(drop=True)


def normalized_imu(cnn, fold, role, imu, device):
    values = json.loads((cnn / f"normalization/fold{fold}.json").read_text())
    if values["fit_intervals"] != len(role) or set(values["train_groups"]) != set(role.sequence_id):
        raise ValueError("IMU normalization group mismatch")
    # Verify the actual training inventory hash in the archived normalization file.
    # Dataset construction in the archived CNN used sequence/start/requested-duration order.
    raw = imu[role.row.to_numpy()].astype(np.float64)
    if not np.allclose(raw.mean((0, 1)), values["mean"], rtol=1e-6, atol=2e-7):
        raise ValueError("IMU mean does not reproduce frozen inner-training fit")
    if not np.allclose(raw.std((0, 1)), values["raw_population_std"], rtol=1e-6, atol=2e-7):
        raise ValueError("IMU SD does not reproduce frozen inner-training fit")
    tensor = (imu - np.asarray(values["mean"], dtype=np.float32)) / np.asarray(values["std_for_transform"], dtype=np.float32)
    tensor[..., np.asarray(values["sigma_below_1e-6"], bool)] = 0
    return torch.as_tensor(tensor, device=device)


class ViewBank:
    def __init__(self, repo, fold, work, train):
        obs = pd.read_parquet(work / "inputs/observations.parquet")
        self.meta = obs
        self.scalar = np.load(work / "inputs/scalar.npy", mmap_mode="r")
        norm = json.loads((repo / f"experiments/accuracy_upgrade/cache/dev/fold_{fold}/training_normalizer.json").read_text())
        if set(norm["train_groups"]) != set(train.sequence_id) or len(norm["scalar_feature_names"]) != 34:
            raise ValueError("PPN scalar normalization mismatch")
        self.mean = np.asarray(norm["scalar_mean"], np.float32)
        self.std = np.asarray(norm["scalar_std"], np.float32)
        self.times = obs.event_timestamp_s.to_list()
        self.pressures = obs.event_pressure_pa.to_list()
        self.flags = obs.event_anomaly.to_list()
        self.durations = obs.duration.to_numpy(dtype=float)

    def augment(self, rows, seed, epoch):
        # Index order matches WindowDataset.window_ids (sorted physical IDs).
        # Branch 0 is the supervised view of the frozen PPN loss L0.
        values = self.scalar[rows, 0].copy()
        for index, row in enumerate(rows):
            payload = f"{seed}|{epoch}|{index}|0".encode()
            rng = np.random.default_rng(int.from_bytes(hashlib.sha256(payload).digest()[:8], "little"))
            chosen = rng.integers(5)
            if chosen < 4:
                values[index] = self.scalar[row, chosen]
                continue
            prob = rng.uniform(0.3, 1.0)
            thin_rng = np.random.default_rng(int(rng.integers(0, 2**32 - 1)))
            keep = thin_rng.random(len(self.times[row])) < prob
            keep[[0, -1]] = True
            t = self.times[row][keep]
            p = self.pressures[row][keep]
            logp = np.log(p / p[0])
            rates = np.diff(p) / np.diff(t)
            changes = np.diff(rates) if len(rates) > 1 else np.zeros(1)
            # Other scalar entries are fixed endpoint or full-window IMU quantities.
            values[index, 4:6] = changes.mean(), changes.std()
            values[index, 7:13] = (len(t), len(t) / max(self.durations[row], 1e-12), logp.mean(),
                                   logp.std(), np.ptp(logp), self.flags[row][keep].mean())
            values[index, 15] = prob
        if not np.isfinite(values).all():
            raise ValueError("Nonfinite augmentation")
        return (values - self.mean) / self.std

    def native(self, rows):
        return (self.scalar[rows, 0] - self.mean) / self.std


def model_instance():
    from model_tian2026_cnn_bilstm import Tian2026CNNBiLSTMCF

    class InputMatchedCNN(Tian2026CNNBiLSTMCF):
        def __init__(self):
            super().__init__()
            self.head[0] = nn.Linear(128 + 34, 256)

        def forward(self, imu, scalar):
            seq = imu.transpose(1, 2)
            encoded = torch.cat([self.branch3(seq), self.branch5(seq), self.branch7(seq)], dim=1)
            _, (hidden, _) = self.bilstm(self.conv_dropout(encoded).transpose(1, 2))
            return self.head(torch.cat([hidden[-2], hidden[-1], scalar], dim=1)).squeeze(-1)
    return InputMatchedCNN()


@torch.no_grad()
def predict(model, imu, scalar, physics):
    model.eval()
    pred = [physics[a:a+128] + model(imu[a:a+128], scalar[a:a+128]) for a in range(0, len(imu), 128)]
    return torch.cat(pred).cpu().numpy()


def macro(frame, prediction):
    err = np.square(np.asarray(prediction, dtype=float) - frame["delta_h_reference"].to_numpy(float))
    return float(np.sqrt(pd.Series(err).groupby(frame.sequence_id.to_numpy()).mean()).mean())


def run_train(repo, cnn, work, fold, seed, device):
    out = work / f"runs/fold{fold}_seed{seed}"
    out.mkdir(parents=True, exist_ok=True)
    if (out / "complete.json").exists():
        c = json.loads((out / "complete.json").read_text())
        if digest(out / "best.pt") != c["checkpoint_sha256"]:
            raise ValueError("Completed checkpoint hash mismatch")
        return
    if (out / "epoch.jsonl").exists():
        stamp = str(time.time_ns())
        (out / "epoch.jsonl").rename(out / f"prior_{stamp}.jsonl")
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=True)
    meta = pd.read_parquet(work / "inputs/observations.parquet")
    train = role_frame(repo, fold, "train", meta)
    valid = role_frame(repo, fold, "validation", meta)
    bank = ViewBank(repo, fold, work, train)
    imu = normalized_imu(cnn, fold, train, np.load(work / "inputs/imu.npy", mmap_mode="r"), device)
    xtrain, xval = imu[train.row.to_numpy()], imu[valid.row.to_numpy()]
    del imu
    rows = train.row.to_numpy()
    tensor = lambda a: torch.as_tensor(np.asarray(a, dtype=np.float32), device=device)
    vscalar = tensor(bank.native(valid.row.to_numpy()))
    phy, y, vphy = tensor(train.delta_h_physics), tensor(train.delta_h_reference), tensor(valid.delta_h_physics)
    model = model_instance().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=.5, patience=8, min_lr=1e-6)
    loss_fn = nn.SmoothL1Loss(beta=0.1)
    generator = torch.Generator().manual_seed(seed)
    best, bad, start = float("inf"), 0, time.perf_counter()
    for epoch in range(200):
        scalar = tensor(bank.augment(rows, seed, epoch))
        model.train()
        for indices in torch.randperm(len(rows), generator=generator).split(32):
            ids = indices.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(phy[ids] + model(xtrain[ids], scalar[ids]), y[ids])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True)
            optimizer.step()
        score = macro(valid, predict(model, xval, vscalar, vphy))
        if not np.isfinite(score):
            raise ValueError("Nonfinite validation RMSE")
        scheduler.step(score)
        if score < best - 1e-12:
            best, best_epoch, bad = score, epoch + 1, 0
            torch.save(model.state_dict(), out / "best.tmp.pt")
            (out / "best.tmp.pt").replace(out / "best.pt")
        else:
            bad += 1
        progress = dict(fold=fold, seed=seed, epoch=epoch+1, val_macro16_m=score, best=best,
                        elapsed_s=time.perf_counter()-start, bad_epochs=bad)
        with (out / "epoch.jsonl").open("a") as f:
            print(json.dumps(progress), file=f)
        print(json.dumps(progress), flush=True)
        if bad >= 20:
            break
    write_json(out / "complete.json", {**progress, "best_epoch": best_epoch, "checkpoint_sha256": digest(out / "best.pt"),
         "parameter_count": sum(p.numel() for p in model.parameters()), "train_windows": len(train), "validation_windows": len(valid),
         "train_groups": sorted(train.sequence_id.unique()), "validation_groups": sorted(valid.sequence_id.unique()),
         "outer_test_used_for_training": False, "selection": "inner-validation native 16-s sequence-macro RMSE",
         "architecture": "archived CNN-BiLSTM plus 34 normalized PPN features on the first regression layer"})


def run_eval(repo, cnn, work, device):
    freeze = {}
    for fold in range(5):
        for seed in SEEDS:
            run = work / f"runs/fold{fold}_seed{seed}"
            manifest = json.loads((run / "complete.json").read_text())
            observed = digest(run / "best.pt")
            if manifest["fold"] != fold or manifest["seed"] != seed or manifest["checkpoint_sha256"] != observed:
                raise ValueError("Incomplete or changed experiment")
            freeze[run.name] = observed
    out = work / "results"
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / "freeze.json", freeze)
    meta = pd.read_parquet(work / "inputs/observations.parquet")
    old = pd.read_csv(cnn / "results/advio_outer_test_predictions.csv")
    parts = []
    for fold in range(5):
        train = role_frame(repo, fold, "train", meta)
        test = role_frame(repo, fold, "test", meta)
        bank = ViewBank(repo, fold, work, train)
        imu = normalized_imu(cnn, fold, train, np.load(work / "inputs/imu.npy", mmap_mode="r"), device)[test.row.to_numpy()]
        scalar = torch.tensor(bank.native(test.row.to_numpy()), device=device)
        phy = torch.tensor(test.delta_h_physics.to_numpy(np.float32), device=device)
        for seed in SEEDS:
            model = model_instance().to(device)
            model.load_state_dict(torch.load(work / f"runs/fold{fold}_seed{seed}/best.pt", map_location=device, weights_only=True))
            part = test.drop(columns="row").assign(fold=fold, seed=seed, fair_cnn_m=predict(model, imu, scalar, phy))
            prior = old.loc[old.fold.eq(fold) & old.seed.eq(seed)]
            part = part.merge(prior[KEY + ["baseline_prediction_m", "delta_h_reference", "window_start", "window_end"]],
                              on=KEY, suffixes=("", "_old"), how="outer", validate="one_to_one", indicator=True)
            if not part.pop("_merge").eq("both").all():
                raise ValueError("Original CNN and new CNN outer-test inventories differ")
            for name in ("window_start", "window_end", "delta_h_reference"):
                if not np.allclose(part[name], part.pop(name + "_old"), rtol=0, atol=1e-8):
                    raise ValueError("Original CNN interval endpoints or targets differ")
            parts.append(part)
    paired = pd.concat(parts, ignore_index=True)
    if len(paired) != 3257 * 3 or paired.sequence_id.nunique() != 23 or not np.isfinite(paired.fair_cnn_m).all():
        raise ValueError("Unexpected test support or nonfinite output")
    paired.to_parquet(out / "window_predictions.parquet", index=False)
    records = []
    for (fold, seed, seq), rows in paired.groupby(["fold", "seed", "sequence_id"]):
        record = {"fold": fold, "seed": seed, "sequence_id": seq, "n": len(rows)}
        for key, col in [("fair_cnn", "fair_cnn_m"), ("original_cnn", "baseline_prediction_m"), ("physics", "delta_h_physics")]:
            record[f"{key}_rmse_m"] = np.sqrt(np.mean((rows[col] - rows.delta_h_reference)**2))
        records.append(record)
    errors = pd.DataFrame(records)
    ppn = pd.read_csv(repo / "experiments/accuracy_upgrade/accuracy_upgrade_per_sequence.csv", dtype={"seed": str})
    ppn = ppn[ppn.sampling_view.eq("native") & ppn.horizon.eq("16s") & ppn.seed.isin(map(str, SEEDS))].copy()
    ppn["seed"] = ppn.seed.astype(int)
    errors = errors.merge(ppn[["sequence_id", "seed", "n", "rmse_m"]].rename(columns={"rmse_m":"ppn_rmse_m"}),
                          on=["seed", "sequence_id", "n"], how="outer", validate="one_to_one", indicator=True)
    if not errors.pop("_merge").eq("both").all():
        raise ValueError("PPN sequence-level evaluation support mismatch")
    errors.to_csv(out / "paired_by_seed_and_sequence.csv", index=False)
    cols = ["fair_cnn_rmse_m", "original_cnn_rmse_m", "ppn_rmse_m", "physics_rmse_m"]
    seq = errors.groupby("sequence_id", as_index=False)[cols].mean()
    for comparator in ("original_cnn", "ppn", "physics"):
        seq[f"fair_minus_{comparator}_m"] = seq.fair_cnn_rmse_m - seq[f"{comparator}_rmse_m"]
    seq.to_csv(out / "paired_by_sequence.csv", index=False)
    results = {key: float(seq[key].mean()) for key in cols}
    if not np.isclose(results["ppn_rmse_m"], 0.37414660582271786, atol=1e-8):
        raise ValueError("PPN aggregation does not reproduce the submitted result")
    if not np.isclose(results["original_cnn_rmse_m"], 0.42667936094650394, atol=1e-8):
        raise ValueError("Original CNN aggregation does not reproduce the submitted result")
    write_json(out / "summary.json", {"sequence_macro_16s_rmse_m": results,"n_sequences":len(seq),
        "n_intervals_per_seed":len(paired)//3, "seeds":list(SEEDS), "preprocessing":"fold inner-training normalized",
        "checkpoint_rule":"lowest inner-validation native 16-s sequence-macro RMSE",
        "interpretation":"The new comparison changes CNN inputs and adds PPN training-view augmentation. "
                         "It estimates performance under jointly aligned information and augmentation."})
    print(json.dumps(results))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["prepare", "train", "evaluate"])
    p.add_argument("--repo", type=Path, required=True, help="Root containing splits and experiments/accuracy_upgrade")
    p.add_argument("--cnn-root", type=Path, help="Archived adapted CNN directory, default REPO/experiments/tian2026_cnn_bilstm_cross_dataset")
    p.add_argument("--work", type=Path, required=True, help="A separate output directory for the new experiment")
    p.add_argument("--fold", type=int, choices=range(5))
    p.add_argument("--seed", type=int, choices=SEEDS)
    p.add_argument("--device", default="cuda")
    args = p.parse_args()
    repo = args.repo.resolve()
    cnn = (args.cnn_root or repo/"experiments/tian2026_cnn_bilstm_cross_dataset").resolve()
    work = args.work.resolve()
    if cnn == work or cnn in work.parents or repo / "experiments/accuracy_upgrade" in [work, *work.parents]:
        p.error("Use a dedicated new output directory outside the frozen experiments")
    sys.path.insert(0, str(cnn / "src"))
    os.environ["TIAN2026_UPSTREAM_ROOT"] = str(repo)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.set_num_threads(max(1, int(os.environ.get("OMP_NUM_THREADS", "1"))))
    get_folds(repo)
    if args.stage == "prepare":
        prepare(repo, cnn, work)
    elif args.stage == "train":
        if args.fold is None or args.seed is None:
            p.error("train requires --fold and --seed")
        run_train(repo, cnn, work, args.fold, args.seed, torch.device(args.device))
    else:
        run_eval(repo, cnn, work, torch.device(args.device))


if __name__ == "__main__":
    main()

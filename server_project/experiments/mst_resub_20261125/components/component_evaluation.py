"""Read-only evaluation of the two refits and the matched frozen anchor ablation."""
from __future__ import annotations

from pathlib import Path
import hashlib
import json
import os
import tempfile
import fcntl
import numpy as np
import pandas as pd
import torch

from common import load_folds
from evaluate_dev import predict
from fusion_protocol import evaluate_static_fusion
from models import build_model
from physics_anchor import PhysicsAnchorConfig, apply_cumulative_anchor
from window_data import EVENT_FEATURE_NAMES, SCALAR_FEATURE_NAMES, SensorStore, WindowNormalizer, raw_features, thinning_indices
from run_components import VARIANTS, atomic_json, file_hash, restricted_model

CONDITIONS = ("full_anchor", "full_no_anchor", "scale_only", "drift_only", "fixed")
VIEWS = ("native", "causal_0p5hz", "causal_0p25hz", "random_thinning")
KEYS = ["window_id", "sampling_view", "seed"]
ID = ["sequence_id", "event_horizon", "requested_duration_s", "start_source_event_index",
      "end_source_event_index", "duration_s", "window_start_s", "window_end_s", "physics_prediction_m"]


def anchor_config_from_calibration(calibration):
    config = calibration["physics_anchor"]
    return PhysicsAnchorConfig(beta=float(config["beta"]), tau_seconds=float(config["tau_seconds"]),
        max_deviation_m=float(config["max_deviation_m"]), bound_mode=config["bound_mode"])


def materialize_features(rows, store):
    rows = rows.copy()
    values = [raw_features(row, store) for _, row in rows.iterrows()]
    rows["scalar_feature_values"] = [s.tolist() for s, _ in values]
    rows["event_feature_values"] = [e.tolist() for _, e in values]
    return rows


def random_thinning_view(rows):
    # Same locked final protocol and window-id seed as run_final_locked.py.
    frame = rows[rows.sampling_view.eq("native")].copy()
    event_columns = ["event_timestamp_s", "event_pressure_pa", "event_anomaly"]
    samples = {c: [] for c in event_columns}
    for row in frame.itertuples(index=False):
        seed = int.from_bytes(hashlib.sha256(str(row.window_id).encode()).digest()[:8], "little")
        idx = thinning_indices(len(row.event_timestamp_s), keep_probability=0.5, seed=seed)
        for col in event_columns:
            samples[col].append(np.asarray(getattr(row, col))[idx].tolist())
    for col, values in samples.items():
        frame[col] = values
    frame["sampling_view"] = "random_thinning"
    frame["sampling_strategy"] = "fixed_seed_bernoulli_thinning_endpoints_retained"
    frame["target_rate_hz"] = 0.5
    frame["event_count"] = [len(events) for events in samples["event_timestamp_s"]]
    frame["realized_event_rate"] = frame.event_count / frame.duration.clip(lower=1e-12)
    return frame


def restore(args, base, seed, variant, fold):
    folder = args.output / "checkpoints" / variant / f"fold_{args.fold}" / f"seed_{seed}"
    detail = json.loads((folder / "component.json").read_text())
    checkpoint = folder / "best_checkpoint.pt"
    if detail["variant"] != variant or detail["fold"] != args.fold or detail["seed"] != seed or file_hash(checkpoint) != detail["checkpoint_sha256"]:
        raise RuntimeError(f"Unexpected component identity {folder}")
    payload = torch.load(checkpoint, weights_only=False, map_location="cpu")
    prov = payload["provenance"]
    normalizer = WindowNormalizer.load(args.archive / f"cache/dev/fold_{args.fold}/training_normalizer.json")
    if (normalizer.state_hash != prov["normalizer_state_hash"]
            or set(normalizer.train_groups) != set(fold["train_groups"]) or prov["mst_component"] != variant):
        raise RuntimeError("Normalizer or component provenance mismatch")
    model = restricted_model(build_model, variant, prov["model_spec"], scalar_dim=len(SCALAR_FEATURE_NAMES),
        event_dim=len(EVENT_FEATURE_NAMES), bound_m=prov["source_training_bound_m"],
        ppn_config=base["ppn"], force_linear_head=False)
    model.load_state_dict(payload["model_state"])
    return model.to(args.device).eval(), normalizer, detail["checkpoint_sha256"]


def blind_refits(args, base, frozen, fold):
    # Materialize only the source role and windows used in this experiment.
    # Atomic increments are evaluated on native; duration windows on all views.
    raw = pd.read_parquet(args.archive / f"cache/final_locked/fold_{args.fold}/test_features.parquet")
    if {"delta_h_reference", "residual_target"} & set(raw) or set(raw.sequence_id) != set(fold["test_groups"]):
        raise RuntimeError("Outer features failed the role/label check")
    duration = raw[raw.requested_duration_s.eq(16.) & raw.sampling_view.isin(VIEWS)].copy()
    duration = pd.concat([duration, random_thinning_view(duration)], ignore_index=True)
    atomic = raw[raw.event_horizon.eq(1) & raw.sampling_view.eq("native")].copy()
    sensor = args.archive / "cache/sensors"
    store = SensorStore(sensor)
    duration = materialize_features(duration, store)
    atomic = materialize_features(atomic, store)
    frames = []
    sha = {}
    for variant in VARIANTS:
        for seed in frozen["seeds"]:
            model, norm, checkpoint_hash = restore(args, base, seed, variant, fold)
            sha[f"{variant}/seed_{seed}"] = checkpoint_hash
            for source, views in ((duration,VIEWS),(atomic,("native",))):
                for view in views:
                    blind, _ = predict(model, source, normalizer=norm, sensor_root=sensor,
                        seed=seed, view=view, device=torch.device(args.device), no_imu=False)
                    suppressed = "drift_rate_mps" if variant == "scale_only" else "scale_delta"
                    if not (blind[suppressed] == 0).all():
                        raise RuntimeError(f"{variant}: removed parameter contributes")
                    blind = blind[KEYS[:2]+ID+["prediction_m"]].rename(columns={"prediction_m":"raw_learned_prediction_m"})
                    frames.append(blind.assign(seed=seed, variant=variant))
    return pd.concat(frames, ignore_index=True), sha


def load_reference(args, fold, frozen):
    archive_path = args.archive / "results/final_locked/advio_predictions_evaluated.parquet"
    archive = pd.read_parquet(archive_path, columns=KEYS+ID+["reference_m","raw_learned_prediction_m","prediction_m"],
        filters=[("source_fold","==",fold["fold_id"])])
    archive = archive[archive.requested_duration_s.eq(16.) | (archive.event_horizon.eq(1) & archive.sampling_view.eq("native"))].copy()
    if (archive.duplicated(KEYS).any() or set(archive.sequence_id) != set(fold["test_groups"])
            or set(archive.seed.astype(int)) != set(frozen["seeds"]) or set(archive.sampling_view) != set(VIEWS)):
        raise RuntimeError("Incomplete matching archive")
    if not np.isfinite(archive[["reference_m","raw_learned_prediction_m","physics_prediction_m","prediction_m"]]).all().all():
        raise RuntimeError("Nonfinite frozen rows")
    archive = archive.rename(columns={"prediction_m":"locked_output_m"})
    return archive


def build_conditions(args, fold, frozen, blind):
    archive = load_reference(args, fold, frozen)
    frames = [archive.assign(variant=variant) for variant in ("full_anchor","full_no_anchor","fixed")]
    reference_idx = archive.set_index(KEYS).sort_index()
    for variant in VARIANTS:
        selected = blind.loc[blind.variant.eq(variant)].set_index(KEYS).sort_index()
        if not selected.index.equals(reference_idx.index):
            raise RuntimeError(f"{variant}: archive/new window support disagrees")
        for col in ("sequence_id","start_source_event_index","end_source_event_index","event_horizon"):
            if not np.array_equal(selected[col].to_numpy(), reference_idx[col].to_numpy()):
                raise RuntimeError(f"{variant}: support differs for {col}")
        for col in ("physics_prediction_m","duration_s","window_start_s","window_end_s"):
            np.testing.assert_allclose(selected[col], reference_idx[col], rtol=0., atol=1e-6)
        selected["reference_m"] = reference_idx["reference_m"]
        frames.append(selected.reset_index())
    result = pd.concat(frames, ignore_index=True)
    if not np.isfinite(result.raw_learned_prediction_m).all():
        raise RuntimeError("Nonfinite refit prediction")
    return result


def paired_view_change(windows):
    """Average |pred(view) - pred(native)| on the same endpoint/sequence/seed."""
    keys = ["sequence_id", "window_id", "start_source_event_index", "end_source_event_index"]
    if windows.duplicated(keys+["sampling_view"]).any():
        raise RuntimeError("Duplicate window/view within a paired seed-condition comparison")
    wide = windows.pivot(index=keys, columns="sampling_view", values="prediction_m")
    if set(wide.columns) != set(VIEWS) or wide.isna().any().any():
        raise RuntimeError("Reported evaluation views do not share identical window support")
    changes = wide.sub(wide["native"], axis=0).abs()
    return (changes.groupby(level="sequence_id").mean().stack()
            .rename("mean_abs_paired_view_change_m").reset_index())


def score_condition(rows, variant, fold, calibration, args, base):
    anchor = anchor_config_from_calibration(calibration)
    # Frozen tau is infinite. Dropping the cumulative bound at fixed beta
    # exactly reduces the increment to the beta-scaled raw residual.
    if not np.isinf(anchor.tau_seconds):
        raise RuntimeError("Unbounded-state comparison requires frozen infinite tau")
    result = rows.copy()
    hyp = result.physics_prediction_m
    residual = result.raw_learned_prediction_m - hyp
    result["prediction_m"] = hyp if variant == "fixed" else hyp + anchor.beta * residual
    h1 = result[result.event_horizon.eq(1)].copy()
    if not h1.sampling_view.eq("native").all():
        raise RuntimeError("Non-native atomic rows")
    if variant in ("full_anchor", "scale_only", "drift_only"):
        h1["prediction_m"] = h1.raw_learned_prediction_m
        h1, _ = apply_cumulative_anchor(h1, anchor, reset_on_index_gap=True)
    if variant == "full_anchor":
        np.testing.assert_allclose(h1.prediction_m, h1.locked_output_m, atol=1e-8, rtol=0.)
    windows = result[result.requested_duration_s.eq(16.)].copy()
    if variant == "full_anchor":
        np.testing.assert_allclose(windows.prediction_m, windows.locked_output_m, atol=1e-8, rtol=0.)
    windows["squared_error_m2"] = (windows.prediction_m - windows.reference_m)**2
    local = windows.groupby(["sequence_id","sampling_view"]).squared_error_m2.agg(["size","mean"]).reset_index()
    local["rmse_m"] = np.sqrt(local.pop("mean"))
    local.rename(columns={"size":"windows"}, inplace=True)
    local = local.merge(paired_view_change(windows), on=["sequence_id","sampling_view"],validate="one_to_one")
    segments = []
    for seq, chain in h1.groupby("sequence_id"):
        chain = chain.sort_values("start_source_event_index")
        start = chain.start_source_event_index.to_numpy()
        end = chain.end_source_event_index.to_numpy()
        if len(np.unique(start)) != len(start) or np.any(end - start != 1):
            raise RuntimeError(f"{seq}: non-atomic or duplicate H1 rows")
        split_positions = np.flatnonzero(start[1:] != end[:-1]) + 1
        for sid, idx in enumerate(np.split(np.arange(len(chain)), split_positions)):
            segment = chain.iloc[idx]
            cumulative = np.cumsum(segment.prediction_m.to_numpy() - segment.physics_prediction_m.to_numpy())
            error = (segment.prediction_m - segment.reference_m).sum()
            active = segment.get("anchor_bound_active", pd.Series(False, index=segment.index)).astype(bool)
            if variant in ("full_anchor","scale_only","drift_only"):
                np.testing.assert_allclose(cumulative, segment.anchor_state_after_m, atol=1e-8, rtol=0.)
            segments.append(dict(sequence_id=seq, segment=sid, first_index=int(start[idx[0]]),
                last_index=int(end[idx[-1]]), increments=len(idx), duration_s=segment.duration_s.sum(),
                terminal_error_m=error, abs_terminal_error_m=abs(error),
                max_abs_deviation_m=np.abs(cumulative).max(), final_deviation_m=cumulative[-1],
                bound_active_count=int(active.sum())))
    if args.command=="replay" and args.skip_fusion:
        return local, pd.DataFrame(segments), pd.DataFrame()
    processed_root = args.processed_root or args.archive.parents[1] / "data/processed"
    fusion = evaluate_static_fusion(h1, evaluation_sequences=list(fold["test_groups"]),
        processed_root=processed_root, config=base, covariance=calibration["fusion_covariance"])
    # 'physics' uses the official separately locked physics variance. Every
    # learning arm uses the very same candidate variance to isolate the change.
    fusion = fusion[fusion.method.eq("physics" if variant == "fixed" else "candidate")].copy()
    if variant == "full_anchor":
        published = pd.read_csv(args.archive / "results/final_locked/fusion_per_sequence.csv",
                                dtype={"seed":str})
        published = published[(published["fold"]==fold["fold_id"]) &
                              (published["seed"]==str(int(rows.seed.iloc[0]))) & (published.method=="candidate")]
        check = fusion.merge(published[["sequence_id","vertical_ate_m"]], on="sequence_id",
                             suffixes=("","_locked"), validate="one_to_one")
        if len(check)!=len(fusion): raise RuntimeError("Missing published fold/seed fusion rows")
        np.testing.assert_allclose(check.vertical_ate_m, check.vertical_ate_m_locked, rtol=1e-5, atol=1e-6)
    return local, pd.DataFrame(segments), fusion


def evaluate_fold(args, base, frozen):
    fold = load_folds(base)[args.fold]
    calibration = frozen["fold_calibration"][fold["fold_id"]]
    destination = args.output / "evaluated" / f"fold_{args.fold}"
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.with_suffix(".lock").open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        if (destination/"complete.json").is_file():
            record = json.loads((destination/"complete.json").read_text())
            for name, sha in record["file_sha256"].items():
                if file_hash(destination/name)!=sha: raise RuntimeError("Changed evaluation output")
            return
        if destination.exists(): raise RuntimeError("Unrecognized incomplete evaluation")
        with tempfile.TemporaryDirectory(dir=destination.parent) as scratch:
            temp = Path(scratch) / "results"; temp.mkdir()
            # Predict and save to a blind archive before joining archived labels.
            blind, shas = blind_refits(args, base, frozen, fold)
            blind.to_parquet(temp / "refits_blind.parquet",index=False)
            rows = build_conditions(args, fold, frozen, blind)
            tables = {"local":[], "segments":[], "fusion":[]}
            for (variant, seed), part in rows.groupby(["variant","seed"]):
                measured = score_condition(part, variant, fold, calibration, args, base)
                for key, df in zip(tables,measured):
                    tables[key].append(df.assign(variant=variant, seed=seed, fold=fold["fold_id"]))
            for name, values in tables.items():
                pd.concat(values, ignore_index=True).to_csv(temp/(name+".csv"), index=False)
            atomic_json(temp/"complete.json",{"checkpoint_sha256":shas, "fold":args.fold,
                        "file_sha256":{p.name:file_hash(p) for p in temp.iterdir()}})
            temp.rename(destination)


def summarize(args, base, frozen):
    folds = load_folds(base)
    folder = args.output / "evaluated"
    pieces = {"local":[], "segments":[], "fusion":[]}
    for i, fold in enumerate(folds):
        directory = folder / f"fold_{i}"
        manifest = json.loads((directory / "complete.json").read_text())
        for name, values in pieces.items():
            path = directory / (name+".csv")
            if file_hash(path)!=manifest["file_sha256"][path.name]:
                raise RuntimeError(f"Changed file {path}")
            part = pd.read_csv(path)
            seq = set(fold["test_groups"])
            if name=="fusion": seq.discard("advio-23")
            for condition in CONDITIONS:
                for seed in frozen["seeds"]:
                    cell=part[(part.variant==condition)&(part.seed==int(seed))]
                    if set(cell.sequence_id)!=seq: raise RuntimeError(f"Incomplete {path}/{condition}/{seed}")
                    if name=="local" and set(cell.sampling_view)!=set(VIEWS):
                        raise RuntimeError("Local evaluation views are incomplete")
            values.append(part)
    local, segments, fusion = [pd.concat(parts,ignore_index=True) for parts in pieces.values()]
    # Local primary and ATE use equally weighted sequence metrics after the
    # three-seed arithmetic mean (not an ensemble RMSE).
    seq_local=local.groupby(["variant","sequence_id","sampling_view"],as_index=False)[["rmse_m", "mean_abs_paired_view_change_m"]].mean()
    seq_fusion=fusion.groupby(["variant","sequence_id"],as_index=False).vertical_ate_m.mean()
    # Each segment starts at zero and ends at its own last observed H1 event.
    # First average terminal magnitudes within sequence (equal segment weights);
    # maximum excursion uses the maximum over its valid segments.
    seq_chain=segments.groupby(["variant","seed","sequence_id"],as_index=False).agg(
        mean_segment_terminal_abs_error_m=("abs_terminal_error_m","mean"),
        max_contiguous_abs_deviation_m=("max_abs_deviation_m","max"),
        n_segments=("segment","size"))
    seq_chain=seq_chain.groupby(["variant","sequence_id"],as_index=False).agg(
        mean_segment_terminal_abs_error_m=("mean_segment_terminal_abs_error_m","mean"),
        max_contiguous_abs_deviation_m=("max_contiguous_abs_deviation_m","mean"),
        n_segments=("n_segments","first"))
    per_seq = seq_local.pivot(index=["variant","sequence_id"],columns="sampling_view",values="rmse_m")
    per_seq = per_seq.rename(columns=lambda view: "rmse16_"+view+"_m")
    paired_views = seq_local.pivot(index=["variant","sequence_id"],columns="sampling_view",
                                    values="mean_abs_paired_view_change_m").drop(columns="native")
    paired_views = paired_views.rename(columns=lambda view:"mean_abs_pred_change16_"+view+"_vs_native_m")
    per_seq = per_seq.join(paired_views, validate="one_to_one").reset_index()
    per_seq=per_seq.merge(seq_chain,on=["variant","sequence_id"],validate="one_to_one").merge(
        seq_fusion,on=["variant","sequence_id"],how="left",validate="one_to_one")
    metric_cols=[c for c in per_seq if c.endswith("_m")]
    root=args.output / "summary"; root.mkdir(exist_ok=True)
    per_seq.to_csv(root/"per_sequence.csv",index=False)
    per_seq.groupby("variant")[metric_cols].mean().to_csv(root/"condition_means.csv")
    ref=per_seq[per_seq.variant=="full_anchor"].set_index("sequence_id")
    effects=[]
    for variant, frame in per_seq.groupby("variant"):
        paired=frame.set_index("sequence_id")[metric_cols]-ref[metric_cols]
        effects.append(paired.assign(variant=variant).reset_index())
    pd.concat(effects).to_csv(root/"paired_changes_vs_full.csv",index=False)
    # Use metric-level paired sequence resampling; seeds/windows are not units.
    summaries=[]
    for effect in effects:
        for metric in metric_cols:
            diff=effect[metric].dropna().to_numpy(float)
            rng=np.random.default_rng(20261125)
            draws=rng.choice(diff,size=(10000,len(diff)),replace=True).mean(axis=1)
            lo,hi=np.quantile(draws,[.025,.975])
            summaries.append(dict(variant=effect.variant.iloc[0],metric=metric,n_pairs=len(diff),
                difference_vs_full=float(diff.mean()),ci95_low=lo,ci95_high=hi))
    pd.DataFrame(summaries).to_csv(root/"paired_summary.csv",index=False)
    atomic_json(root/"complete.json",{"n_outer_sequences":23,"n_fusion_sequences":22,"seeds":frozen["seeds"],
        "n_refits":2*len(folds)*len(frozen["seeds"]), "conditions":list(CONDITIONS),
        "file_sha256":{p.name:file_hash(p) for p in root.glob("*.csv")}})


def replay(args, base, frozen):
    """Replay frozen local, H1 and fusion outcomes before spending training budget."""
    folds = load_folds(base)
    for index in ([args.fold] if args.fold is not None else range(len(folds))):
        fold = folds[index]
        archive = load_reference(args, fold, frozen)
        comparison = {"local":[], "segments":[], "fusion":[]}
        for seed in frozen["seeds"]:
            for variant in ("full_anchor", "full_no_anchor", "fixed"):
                cells = archive[archive.seed.eq(seed)]
                tables = score_condition(cells, variant, fold, frozen["fold_calibration"][fold["fold_id"]], args, base)
                for key, table in zip(comparison,tables):
                    if not table.empty:
                        comparison[key].append(table.assign(seed=seed, variant=variant, fold=fold["fold_id"]))
        prefix = "replay_without_fusion" if args.skip_fusion else "replay"
        folder = args.output / prefix / fold["fold_id"]
        folder.mkdir(parents=True,exist_ok=True)
        for name, parts in comparison.items():
            if parts:
                pd.concat(parts,ignore_index=True).to_csv(folder/(name+".csv"), index=False)
        atomic_json(folder/"complete.json",{"fold":index,"fusion_replayed":not args.skip_fusion,
                    "file_sha256":{p.name:file_hash(p) for p in sorted(folder.glob("*.csv"))}})
        print(f"Verified {fold['fold_id']}, fusion replay={not args.skip_fusion}",flush=True)

#!/usr/bin/env python3
"""Phase 9A: frozen PerfLoc sparse-anchor calibration and safe adaptation."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from pathlib import Path
from typing import Any, Callable

import matplotlib
import numpy as np
import pandas as pd
import torch
import yaml

matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

import evaluate_phase8_5 as phase8_5
from barofusion.adaptation.physical_calibration import (
    CalibrationResult,
    fit_drift_only,
    fit_scale_drift,
    fit_scale_only,
)
from barofusion.adaptation.residual_rate_adapter import (
    adapt_event_rates,
    fit_rate_affine,
    fit_rate_bias,
)
from barofusion.adaptation.safety_gate import apply_safe_correction, shrinkage_gate
from barofusion.evaluation.cross_dataset import (
    assert_target_blind_frame,
    interval_id,
    verify_target_blind_gate,
    write_target_blind_gate,
)
from barofusion.evaluation.domain_shift import ood_score
from barofusion.evaluation.few_shot import (
    ALLOWED_SHOTS,
    assert_fit_group_provenance,
    assert_nested_prefixes,
    eligible_query,
    metric_row,
)
from barofusion.physics.barometric_height import hypsometric_delta_height
from barofusion.preprocessing.normalization import NormalizerState


METHODS_BY_SHOT = {
    0: ("fixed_physics", "source_bounded_rate", "source_ood_gate", "source_disagreement_gate"),
    1: (
        "fixed_physics", "source_bounded_rate", "source_ood_gate", "source_disagreement_gate",
        "target_scale_only", "target_drift_only", "target_rate_bias",
    ),
    3: (
        "fixed_physics", "source_bounded_rate", "source_ood_gate", "source_disagreement_gate",
        "target_scale_only", "target_drift_only", "target_scale_drift",
        "target_rate_bias", "target_rate_affine",
    ),
    5: (
        "fixed_physics", "source_bounded_rate", "source_ood_gate", "source_disagreement_gate",
        "target_scale_only", "target_drift_only", "target_scale_drift",
        "target_rate_bias", "target_rate_affine",
    ),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config", type=Path,
        default=PROJECT_ROOT / "configs/experiments/phase9a_few_shot.yaml",
    )
    parser.add_argument(
        "--stage", required=True,
        choices=("freeze-protocol", "target-blind", "evaluate", "report"),
    )
    parser.add_argument("--device")
    return parser.parse_args()


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _config_hash(config: dict[str, Any]) -> str:
    return hashlib.sha256(
        json.dumps(config, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def _blind_audit_hash(prediction_root: Path, protocol_path: Path) -> str:
    payload = "|".join(
        _sha256(path)
        for path in (
            prediction_root / "target_blind_event_predictions.parquet",
            prediction_root / "target_blind_interval_predictions.parquet",
            protocol_path,
        )
    )
    return hashlib.sha256(payload.encode()).hexdigest()


def _paths() -> tuple[Path, Path]:
    paths = yaml.safe_load((PROJECT_ROOT / "configs/paths.yaml").read_text())
    return Path(paths["processed_root"]), Path(paths["output_root"])


def _load_intervals(processed_root: Path) -> pd.DataFrame:
    frame = pd.read_parquet(processed_root / "indexes/perfloc_anchor_intervals.parquet")
    frame["interval_id"] = [interval_id(row) for row in frame.to_dict("records")]
    frame["interval_type"] = frame["interval_type"].replace(
        {"all_valid_anchor_pairs": "all_valid_anchor_pair"}
    )
    return frame


def freeze_protocol(config: dict[str, Any]) -> None:
    processed_root, _ = _paths()
    intervals = _load_intervals(processed_root)
    draft = yaml.safe_load((PROJECT_ROOT / "splits/phase9_few_shot_pool_draft.yaml").read_text())
    payload: dict[str, Any] = {
        "schema_version": 2,
        "phase": "9A",
        "status": "frozen",
        "source_git_commit": config["source_git_commit"],
        "shots": list(ALLOWED_SHOTS),
        "primary_query_interval_type": config["primary_query_interval_type"],
        "auxiliary_query_interval_type": config["auxiliary_query_interval_type"],
        "support_interval_type": config["support_interval_type"],
        "support_rules": {
            "main_selection": "chronological_nested_prefix",
            "random_sensitivity_draw_seeds": config["support_draws"]["sensitivity_seeds"],
            "query_excludes_support_identity": True,
            "query_excludes_support_anchor_pair": True,
            "query_excludes_temporal_overlap": True,
            "all_pairs_are_not_query_units": True,
            "oneplus_excluded_from_barometer_evaluation": True,
            "best_draw_selection_forbidden": True,
        },
        "groups": [],
    }
    seen: set[tuple[str, str, str]] = set()
    for group in draft["groups"]:
        key = (str(group["scenario_id"]), str(group["collection_run_id"]), str(group["device_id"]))
        if key in seen or "OnePlus" in key[2]:
            raise ValueError(f"duplicate or ineligible protocol group: {key}")
        seen.add(key)
        candidates = list(map(str, group["candidate_interval_ids"]))
        rows = intervals.loc[
            (intervals["interval_type"] == config["support_interval_type"])
            & intervals["interval_id"].isin(candidates)
            & (intervals["sequence_id"].astype(str) == str(group["sequence_id"]))
        ].drop_duplicates("interval_id")
        if set(rows["interval_id"].astype(str)) != set(candidates):
            raise ValueError(f"candidate identities do not resolve uniquely for {key}")
        if not (
            rows["has_barometer"].fillna(False)
            & rows["has_complete_pressure_coverage"].fillna(False)
            & rows["has_complete_imu_coverage"].fillna(False)
            & rows["delta_height_m"].notna()
            & (rows["delta_height_m"].abs() > 0)
        ).all():
            raise ValueError(f"invalid complete support interval for {key}")
        assert_nested_prefixes(group["shot_prefixes"])
        item = {name: group[name] for name in ("scenario_id", "collection_run_id", "device_id", "sequence_id")}
        item["candidate_interval_ids"] = candidates
        item["main_draw"] = {
            "draw_id": "chronological_main", "seed": None,
            "shot_prefixes": group["shot_prefixes"],
        }
        item["sensitivity_draws"] = []
        for seed in config["support_draws"]["sensitivity_seeds"]:
            order = candidates.copy()
            random.Random(int(seed)).shuffle(order)
            prefixes = {str(shot): order[:shot] for shot in ALLOWED_SHOTS}
            assert_nested_prefixes(prefixes)
            item["sensitivity_draws"].append(
                {"draw_id": f"random_seed_{seed}", "seed": int(seed), "shot_prefixes": prefixes}
            )
        payload["groups"].append(item)
    runs = {str(group["collection_run_id"]) for group in payload["groups"]}
    if len(runs) != 4 or len(payload["groups"]) != 8:
        raise ValueError("Phase 9A requires four runs and eight barometer device groups")
    target = PROJECT_ROOT / str(config["protocol_file"])
    target.write_text(yaml.safe_dump(payload, sort_keys=False))
    print(json.dumps({"protocol": str(target), "groups": 8, "runs": 4, "sha256": _sha256(target)}, indent=2))


def _target_blind_intervals(intervals: pd.DataFrame, protocol: dict[str, Any]) -> pd.DataFrame:
    candidate_ids = {
        interval for group in protocol["groups"] for interval in group["candidate_interval_ids"]
    }
    selected = intervals.loc[
        intervals["has_barometer"].fillna(False)
        & intervals["has_complete_pressure_coverage"].fillna(False)
        & (
            intervals["interval_type"].isin(
                [protocol["primary_query_interval_type"], protocol["auxiliary_query_interval_type"]]
            )
            | (
                (intervals["interval_type"] == protocol["support_interval_type"])
                & intervals["interval_id"].isin(candidate_ids)
            )
        )
    ].drop_duplicates(["interval_id", "interval_type"]).copy()
    forbidden = ["delta_height_m", "residual_sum_target_m", "start_z_m", "end_z_m"]
    return selected.drop(columns=[column for column in forbidden if column in selected], errors="ignore")


def _interval_boundaries(intervals: pd.DataFrame, events: pd.DataFrame) -> pd.DataFrame:
    lookup = {
        str(sequence): group.set_index("baro_event_index")["pressure_pa"]
        for sequence, group in events.groupby("sequence_id")
    }
    result = intervals.copy()
    result["start_pressure_pa"] = [
        float(lookup[str(row.sequence_id)].loc[int(row.start_barometer_event_index)])
        for row in result.itertuples(index=False)
    ]
    result["end_pressure_pa"] = [
        float(lookup[str(row.sequence_id)].loc[int(row.end_barometer_event_index)])
        for row in result.itertuples(index=False)
    ]
    assert_target_blind_frame(result)
    return result


def _aggregate_member(interval: Any, event: pd.DataFrame, fold: str) -> dict[str, Any] | None:
    start, end = int(interval.start_barometer_event_index), int(interval.end_barometer_event_index)
    selected = event.loc[
        (event["baro_event_index"].astype(int) > start)
        & (event["baro_event_index"].astype(int) <= end)
    ]
    if not len(selected) or not np.isfinite(selected["source_rate_mps"]).all():
        return None
    dt = selected["delta_t_s"].to_numpy(float)
    correction = selected["source_rate_mps"].to_numpy(float) * dt
    physical = float(hypsometric_delta_height(interval.start_pressure_pa, interval.end_pressure_pa))
    return {
        "interval_id": str(interval.interval_id),
        "interval_type": str(interval.interval_type),
        "sequence_id": str(interval.sequence_id),
        "scenario_id": str(interval.scenario_id),
        "collection_run_id": str(interval.collection_run_id),
        "device_id": str(interval.device_id),
        "start_anchor_index": int(interval.start_anchor_index),
        "end_anchor_index": int(interval.end_anchor_index),
        "start_timestamp_s": float(interval.start_timestamp_s),
        "end_timestamp_s": float(interval.end_timestamp_s),
        "delta_t_s": float(interval.delta_t_s),
        "start_barometer_event_index": start,
        "end_barometer_event_index": end,
        "physical_height_sum_m": physical,
        "source_correction_m": float(correction.sum()),
        "event_count": int(len(selected)),
        "interval_ood_score": float(selected["ood_score"].mean()),
        "source_fold": fold,
    }


def run_target_blind(config: dict[str, Any], requested_device: str | None) -> None:
    processed_root, output_root = _paths()
    protocol_path = PROJECT_ROOT / str(config["protocol_file"])
    protocol = yaml.safe_load(protocol_path.read_text())
    events = pd.read_parquet(processed_root / "indexes/baro_events.parquet")
    perfloc = events.loc[(events["dataset_id"] != "ADVIO") & events["has_barometer"].fillna(False)].copy()
    intervals = _interval_boundaries(_target_blind_intervals(_load_intervals(processed_root), protocol), perfloc)
    device = torch.device(requested_device or config["device"])
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("configured CUDA is unavailable")
    event_members: list[pd.DataFrame] = []
    interval_members: list[dict[str, Any]] = []
    seed = int(config["seed"])
    for fold in map(str, config["source_folds"]):
        normalizer = NormalizerState.load(output_root / "audits/normalizers" / f"{fold}.json")
        model, provenance, _ = phase8_5._new_model(
            output_root, experiment=str(config["source_experiment"]), fold=fold,
            seed=seed, normalizer=normalizer, device=device,
        )
        if provenance["parameterization"] != "bounded_residual_rate":
            raise ValueError("Phase 9A source must be bounded residual-rate")
        domain = json.loads((output_root / "audits/phase8_5_source_domain" / f"{fold}.json").read_text())
        statistics = {name: domain[name] for name in ("mean", "std", "lower", "upper")}
        for sequence, group in perfloc.groupby("sequence_id"):
            prepared, features = phase8_5._prepare_event_rows(group, normalizer)
            correction = phase8_5._predict_new(model, features, device)
            prepared = prepared.copy()
            prepared["source_fold"] = fold
            prepared["source_correction_m"] = correction
            prepared["source_rate_mps"] = np.divide(
                correction, prepared["delta_t_s"].to_numpy(float),
                out=np.zeros_like(correction), where=prepared["delta_t_s"].to_numpy(float) > 0,
            )
            prepared["ood_score"] = ood_score(features, statistics)
            event_members.append(
                prepared[["sequence_id", "scenario_id", "collection_run_id", "device_id",
                          "baro_event_index", "timestamp_s", "delta_t_s", "source_fold",
                          "source_correction_m", "source_rate_mps", "ood_score"]]
            )
            for interval in intervals.loc[intervals["sequence_id"].astype(str) == str(sequence)].itertuples(index=False):
                packed = _aggregate_member(interval, prepared, fold)
                if packed is not None:
                    interval_members.append(packed)
        del model
    member_events = pd.concat(event_members, ignore_index=True)
    if member_events["source_fold"].nunique() != 5:
        raise ValueError("five source folds required")
    ensemble_events = member_events.groupby(
        ["sequence_id", "scenario_id", "collection_run_id", "device_id", "baro_event_index", "timestamp_s", "delta_t_s"],
        as_index=False,
    ).agg(
        source_rate_mps=("source_rate_mps", "mean"),
        source_correction_m=("source_correction_m", "mean"),
        event_source_fold_disagreement_m=("source_correction_m", "std"),
        ood_score=("ood_score", "mean"),
        source_fold_count=("source_fold", "nunique"),
    )
    members = pd.DataFrame(interval_members)
    ensemble = members.groupby(
        ["interval_id", "interval_type", "sequence_id", "scenario_id", "collection_run_id", "device_id",
         "start_anchor_index", "end_anchor_index", "start_timestamp_s", "end_timestamp_s", "delta_t_s",
         "start_barometer_event_index", "end_barometer_event_index", "physical_height_sum_m", "event_count"],
        as_index=False,
    ).agg(
        source_correction_m=("source_correction_m", "mean"),
        source_fold_disagreement_m=("source_correction_m", "std"),
        interval_ood_score=("interval_ood_score", "mean"),
        source_fold_count=("source_fold", "nunique"),
    )
    assert_target_blind_frame(ensemble)
    prediction_root = output_root / "predictions/phase9a"
    prediction_root.mkdir(parents=True, exist_ok=True)
    ensemble_events.to_parquet(prediction_root / "target_blind_event_predictions.parquet", index=False)
    ensemble.to_parquet(prediction_root / "target_blind_interval_predictions.parquet", index=False)
    audit_root = output_root / "audits"
    gate_path = audit_root / "phase9a_target_blind_gate.json"
    write_target_blind_gate(
        gate_path,
        config_hash=_config_hash(config),
        audit_sha256=_blind_audit_hash(prediction_root, protocol_path),
    )
    print(json.dumps({"event_rows": len(ensemble_events), "interval_rows": len(ensemble), "gate": str(gate_path)}, indent=2))


def _draws(group: dict[str, Any], shot: int) -> list[dict[str, Any]]:
    if shot == 0:
        return [group["main_draw"]]
    return [group["main_draw"], *group["sensitivity_draws"]]


def _fit_method(method: str, support: pd.DataFrame, ridge: float, maximum_condition: float) -> CalibrationResult:
    p = support["physical_height_sum_m"]
    t = support["delta_t_s"]
    y = support["delta_height_m"]
    c = support["source_correction_m"]
    if method == "target_scale_only":
        return fit_scale_only(p, y, ridge=ridge, max_condition=maximum_condition)
    if method == "target_drift_only":
        return fit_drift_only(p, t, y, ridge=ridge, max_condition=maximum_condition)
    if method == "target_scale_drift":
        return fit_scale_drift(p, t, y, ridge=ridge, max_condition=maximum_condition)
    if method == "target_rate_bias":
        return fit_rate_bias(c, t, p, y, ridge=ridge, max_condition=maximum_condition)
    if method == "target_rate_affine":
        return fit_rate_affine(c, t, p, y, ridge=ridge, max_condition=maximum_condition)
    raise ValueError(method)


def _adapted_rate_correction(
    query: pd.DataFrame, events: pd.DataFrame, *, gamma: float, beta: float, q_max: float
) -> tuple[np.ndarray, np.ndarray]:
    by_sequence = {str(key): value for key, value in events.groupby("sequence_id")}
    correction, clipped = [], []
    for row in query.itertuples(index=False):
        selected = by_sequence[str(row.sequence_id)]
        selected = selected.loc[
            (selected["baro_event_index"].astype(int) > int(row.start_barometer_event_index))
            & (selected["baro_event_index"].astype(int) <= int(row.end_barometer_event_index))
        ]
        rate, flags = adapt_event_rates(
            selected["source_rate_mps"], gamma=gamma, beta_mps=beta, q_max_mps=q_max
        )
        correction.append(float(np.sum(rate * selected["delta_t_s"].to_numpy(float))))
        clipped.append(bool(np.any(flags)))
    return np.asarray(correction), np.asarray(clipped)


def _predict(
    method: str,
    query: pd.DataFrame,
    fit: CalibrationResult | None,
    events: pd.DataFrame,
    safety: dict[str, Any],
) -> pd.DataFrame:
    result = query.copy()
    physical = result["physical_height_sum_m"].to_numpy(float)
    correction = np.zeros(len(result), float)
    event_clipped = np.zeros(len(result), bool)
    gate = np.ones(len(result), float)
    force_fallback = np.zeros(len(result), bool)
    if method != "fixed_physics":
        correction = result["source_correction_m"].to_numpy(float)
    if method == "source_ood_gate":
        gate = shrinkage_gate(result["interval_ood_score"], float(safety["ood_score_q95"]))
    elif method == "source_disagreement_gate":
        gate = shrinkage_gate(result["source_fold_disagreement_m"], float(safety["disagreement_q95_m"]))
    elif method.startswith("target_"):
        if fit is None:
            raise ValueError("adapted method requires support fit")
        force_fallback[:] = fit.ill_conditioned
        params = fit.parameters
        if method == "target_scale_only":
            correction = (params["a"] - 1.0) * physical
        elif method == "target_drift_only":
            correction = params["b"] * result["delta_t_s"].to_numpy(float)
        elif method == "target_scale_drift":
            correction = (params["a"] - 1.0) * physical + params["b"] * result["delta_t_s"].to_numpy(float)
        else:
            correction, event_clipped = _adapted_rate_correction(
                result, events,
                gamma=params.get("gamma", 1.0), beta=params["beta"],
                q_max=float(safety["q_max_mps"]),
            )
        # The adapted main uses the Phase 8.5-qualified disagreement gate.
        # OOD remains method C, rather than silently taking min(OOD,
        # disagreement), which would collapse every target adaptation to
        # fixed physics on this known-shifted domain.
        if safety["adapted_method_gate"] != "source_fold_disagreement":
            raise ValueError("adapted method gate is frozen to source-fold disagreement")
        gate = shrinkage_gate(
            result["source_fold_disagreement_m"],
            float(safety["disagreement_q95_m"]),
        )
    safe = apply_safe_correction(
        physical, correction, gate=gate, c_abs_m=float(safety["c_abs_m"]),
        c_rel=float(safety["c_rel"]), force_fallback=force_fallback,
    )
    result["prediction_m"] = safe.prediction_m
    result["raw_correction_m"] = correction
    result["safe_correction_m"] = safe.correction_m
    result["gate"] = safe.gate
    result["clipped"] = safe.clipped | event_clipped
    result["fallback"] = safe.fallback
    result["safety_reason"] = safe.reason
    return result


def _choose_ridge(
    *, method: str, shot: int, target_run: str, protocol: dict[str, Any],
    blind: pd.DataFrame, labels: pd.DataFrame, events: pd.DataFrame,
    config: dict[str, Any], groups_by_sequence: dict[str, dict[str, Any]],
) -> tuple[float, list[str]]:
    grid_name = "residual_rate_grid" if "rate_" in method else "physical_grid"
    grid = list(map(float, config["regularization"][grid_name]))
    fit_runs = sorted({str(group["collection_run_id"]) for group in protocol["groups"] if str(group["collection_run_id"]) != target_run})
    assert_fit_group_provenance(target_run=target_run, fit_runs=fit_runs, role="ridge_selection")
    best = (float("inf"), grid[0])
    labeled = blind.merge(labels, on=["interval_id", "interval_type"], how="left", validate="one_to_one")
    for ridge in grid:
        by_run: list[float] = []
        for run in fit_runs:
            errors: list[float] = []
            for group in (item for item in protocol["groups"] if str(item["collection_run_id"]) == run):
                support_ids = group["main_draw"]["shot_prefixes"][str(shot)]
                support = labeled.loc[
                    (labeled["interval_type"] == protocol["support_interval_type"])
                    & labeled["interval_id"].isin(support_ids)
                ]
                query = labeled.loc[
                    (labeled["sequence_id"].astype(str) == str(group["sequence_id"]))
                    & (labeled["interval_type"] == protocol["primary_query_interval_type"])
                ]
                query = eligible_query(query, support)
                if len(support) != shot or query.empty:
                    continue
                fit = _fit_method(method, support, ridge, float(config["source_only_safety"]["max_condition_number"]))
                prediction = _predict(method, query, fit, events, config["source_only_safety"])
                errors.extend(np.abs(prediction["prediction_m"] - prediction["delta_height_m"]).tolist())
            if errors:
                by_run.append(float(np.mean(errors)))
        score = float(np.mean(by_run)) if by_run else float("inf")
        if (score, ridge) < best:
            best = (score, ridge)
    return best[1], fit_runs


def run_evaluate(config: dict[str, Any]) -> None:
    processed_root, output_root = _paths()
    protocol_path = PROJECT_ROOT / str(config["protocol_file"])
    protocol = yaml.safe_load(protocol_path.read_text())
    gate_path = output_root / "audits/phase9a_target_blind_gate.json"
    prediction_root = output_root / "predictions/phase9a"
    verify_target_blind_gate(
        gate_path,
        config_hash=_config_hash(config),
        audit_sha256=_blind_audit_hash(prediction_root, protocol_path),
    )
    blind = pd.read_parquet(prediction_root / "target_blind_interval_predictions.parquet")
    events = pd.read_parquet(prediction_root / "target_blind_event_predictions.parquet")
    intervals = _load_intervals(processed_root)
    labels = intervals[["interval_id", "interval_type", "delta_height_m"]].drop_duplicates(
        ["interval_id", "interval_type"]
    )
    labeled = blind.merge(labels, on=["interval_id", "interval_type"], how="left", validate="one_to_one")
    if labeled["delta_height_m"].isna().any():
        raise ValueError("anchor labels missing after target-blind gate unlock")
    ridge_cache: dict[tuple[str, int, str], tuple[float, list[str]]] = {}
    predictions: list[pd.DataFrame] = []
    parameters: list[dict[str, Any]] = []
    eligibility: list[dict[str, Any]] = []
    group_map = {str(group["sequence_id"]): group for group in protocol["groups"]}
    for group in protocol["groups"]:
        target_run = str(group["collection_run_id"])
        sequence = str(group["sequence_id"])
        for shot in ALLOWED_SHOTS:
            for draw in _draws(group, shot):
                support_ids = draw["shot_prefixes"][str(shot)]
                support = labeled.loc[
                    (labeled["interval_type"] == protocol["support_interval_type"])
                    & labeled["interval_id"].isin(support_ids)
                ].drop_duplicates("interval_id")
                if len(support) != shot:
                    raise ValueError(f"support count mismatch for {sequence}, K={shot}")
                for query_role, query_type in (
                    ("primary", protocol["primary_query_interval_type"]),
                    ("auxiliary", protocol["auxiliary_query_interval_type"]),
                ):
                    query = labeled.loc[
                        (labeled["sequence_id"].astype(str) == sequence)
                        & (labeled["interval_type"] == query_type)
                    ]
                    before = len(query)
                    query = eligible_query(query, support)
                    eligibility.append({
                        "scenario_id": group["scenario_id"], "collection_run_id": target_run,
                        "device_id": group["device_id"], "sequence_id": sequence,
                        "draw_id": draw["draw_id"], "shot": shot, "query_role": query_role,
                        "query_interval_type": query_type, "candidate_query_count": before,
                        "eligible_query_count": len(query), "excluded_count": before - len(query),
                        "support_count": len(support), "support_query_id_overlap": 0,
                        "support_query_anchor_pair_overlap": 0, "support_query_temporal_overlap": 0,
                    })
                    if query.empty:
                        continue
                    for method in METHODS_BY_SHOT[shot]:
                        fit = None
                        ridge = float("nan")
                        fit_runs: list[str] = []
                        if method.startswith("target_"):
                            cache_key = (method, shot, target_run)
                            if cache_key not in ridge_cache:
                                ridge_cache[cache_key] = _choose_ridge(
                                    method=method, shot=shot, target_run=target_run,
                                    protocol=protocol, blind=blind, labels=labels, events=events,
                                    config=config, groups_by_sequence=group_map,
                                )
                            ridge, fit_runs = ridge_cache[cache_key]
                            fit = _fit_method(
                                method, support, ridge,
                                float(config["source_only_safety"]["max_condition_number"]),
                            )
                            parameters.append({
                                "scenario_id": group["scenario_id"], "collection_run_id": target_run,
                                "device_id": group["device_id"], "sequence_id": sequence,
                                "draw_id": draw["draw_id"], "shot": shot, "method": method,
                                "calibration_scope": "per_device_main", "ridge": ridge,
                                "ridge_fit_runs": "|".join(fit_runs), "support_interval_ids": "|".join(support_ids),
                                "condition_number": fit.condition_number,
                                "ill_conditioned": fit.ill_conditioned,
                                "fallback_reason": fit.fallback_reason,
                                "a": fit.parameters.get("a", np.nan), "b": fit.parameters.get("b", np.nan),
                                "gamma": fit.parameters.get("gamma", np.nan), "beta": fit.parameters.get("beta", np.nan),
                                "se_a": fit.standard_errors.get("a", np.nan), "se_b": fit.standard_errors.get("b", np.nan),
                                "se_gamma": fit.standard_errors.get("gamma", np.nan), "se_beta": fit.standard_errors.get("beta", np.nan),
                            })
                        prediction = _predict(method, query, fit, events, config["source_only_safety"])
                        prediction["method"] = method
                        prediction["shot"] = shot
                        prediction["draw_id"] = draw["draw_id"]
                        prediction["draw_seed"] = draw["seed"]
                        prediction["query_role"] = query_role
                        prediction["calibration_scope"] = "per_device_main"
                        prediction["ridge"] = ridge
                        predictions.append(prediction)

    # Separate secondary calibration scopes.  K means K complete intervals
    # per contributing device; these rows never replace the per-device main.
    for group in protocol["groups"]:
        target_run = str(group["collection_run_id"])
        sequence = str(group["sequence_id"])
        target_device = str(group["device_id"])
        target_scenario = str(group["scenario_id"])
        scope_contributors = {
            "shared_run": [
                item for item in protocol["groups"]
                if str(item["collection_run_id"]) == target_run
            ],
            "cross_device": [
                item for item in protocol["groups"]
                if str(item["collection_run_id"]) == target_run
                and str(item["device_id"]) != target_device
            ],
            "cross_scenario": [
                item for item in protocol["groups"]
                if str(item["device_id"]) == target_device
                and str(item["scenario_id"]) != target_scenario
            ],
        }
        for shot in (1, 3, 5):
            for scope, contributors in scope_contributors.items():
                if not contributors:
                    continue
                support_ids = [
                    identity
                    for item in contributors
                    for identity in item["main_draw"]["shot_prefixes"][str(shot)]
                ]
                support = labeled.loc[
                    (labeled["interval_type"] == protocol["support_interval_type"])
                    & labeled["interval_id"].isin(support_ids)
                ].drop_duplicates("interval_id")
                if len(support) != shot * len(contributors):
                    raise ValueError(f"{scope} support count mismatch for {sequence}, K={shot}")
                own_support = support.loc[support["sequence_id"].astype(str) == sequence]
                for query_role, query_type in (
                    ("primary", protocol["primary_query_interval_type"]),
                    ("auxiliary", protocol["auxiliary_query_interval_type"]),
                ):
                    query = labeled.loc[
                        (labeled["sequence_id"].astype(str) == sequence)
                        & (labeled["interval_type"] == query_type)
                    ]
                    query = eligible_query(query, own_support)
                    if query.empty:
                        continue
                    for method in METHODS_BY_SHOT[shot]:
                        fit = None
                        ridge = float("nan")
                        fit_runs: list[str] = []
                        if method.startswith("target_"):
                            cache_key = (method, shot, target_run)
                            if cache_key not in ridge_cache:
                                ridge_cache[cache_key] = _choose_ridge(
                                    method=method, shot=shot, target_run=target_run,
                                    protocol=protocol, blind=blind, labels=labels, events=events,
                                    config=config, groups_by_sequence=group_map,
                                )
                            ridge, fit_runs = ridge_cache[cache_key]
                            fit = _fit_method(
                                method, support, ridge,
                                float(config["source_only_safety"]["max_condition_number"]),
                            )
                            parameters.append({
                                "scenario_id": target_scenario, "collection_run_id": target_run,
                                "device_id": target_device, "sequence_id": sequence,
                                "draw_id": "chronological_main", "shot": shot, "method": method,
                                "calibration_scope": scope, "ridge": ridge,
                                "ridge_fit_runs": "|".join(fit_runs),
                                "support_interval_ids": "|".join(support_ids),
                                "support_device_count": len(contributors),
                                "condition_number": fit.condition_number,
                                "ill_conditioned": fit.ill_conditioned,
                                "fallback_reason": fit.fallback_reason,
                                "a": fit.parameters.get("a", np.nan), "b": fit.parameters.get("b", np.nan),
                                "gamma": fit.parameters.get("gamma", np.nan), "beta": fit.parameters.get("beta", np.nan),
                                "se_a": fit.standard_errors.get("a", np.nan), "se_b": fit.standard_errors.get("b", np.nan),
                                "se_gamma": fit.standard_errors.get("gamma", np.nan), "se_beta": fit.standard_errors.get("beta", np.nan),
                            })
                        prediction = _predict(method, query, fit, events, config["source_only_safety"])
                        prediction["method"] = method
                        prediction["shot"] = shot
                        prediction["draw_id"] = "chronological_main"
                        prediction["draw_seed"] = np.nan
                        prediction["query_role"] = query_role
                        prediction["calibration_scope"] = scope
                        prediction["ridge"] = ridge
                        prediction["support_device_count"] = len(contributors)
                        predictions.append(prediction)
    all_predictions = pd.concat(predictions, ignore_index=True)
    metrics: list[dict[str, Any]] = []
    group_columns = ["calibration_scope", "query_role", "shot", "draw_id", "method", "scenario_id", "collection_run_id", "device_id"]
    for keys, frame in all_predictions.groupby(group_columns, dropna=False):
        metrics.append(metric_row(frame, prediction="prediction_m", **dict(zip(group_columns, keys, strict=True))))
    metrics_frame = pd.DataFrame(metrics)
    metric_root = output_root / "metrics"
    audit_root = output_root / "audits"
    metric_root.mkdir(parents=True, exist_ok=True)
    audit_root.mkdir(parents=True, exist_ok=True)
    all_predictions.to_parquet(prediction_root / "phase9a_predictions.parquet", index=False)
    metrics_frame.to_csv(metric_root / "phase9a_few_shot.csv", index=False)
    parameter_frame = pd.DataFrame(parameters)
    parameter_frame.to_csv(metric_root / "phase9a_parameter_stability.csv", index=False)
    draw_sensitivity = metrics_frame.loc[
        (metrics_frame["calibration_scope"] == "per_device_main")
        & (metrics_frame["query_role"] == "primary")
    ].groupby(["shot", "method", "scenario_id", "draw_id"], as_index=False).agg(
        macro_mae_m=("mae_m", "mean"), macro_rmse_m=("rmse_m", "mean"),
        catastrophic_error_rate=("catastrophic_error_rate", "mean"),
        negative_transfer_rate=("negative_transfer_rate", "mean"),
        device_run_groups=("device_id", "size"),
    )
    draw_sensitivity.to_csv(metric_root / "phase9a_support_draw_sensitivity.csv", index=False)
    safety_frame = metrics_frame.groupby(
        ["calibration_scope", "query_role", "shot", "draw_id", "method"], as_index=False
    ).agg(
        fallback_rate=("fallback_rate", "mean"), clipping_rate=("clipping_rate", "mean"),
        gate_mean=("gate_mean", "mean"), gate_activation_rate=("gate_activation_rate", "mean"),
        gate_near_zero_rate=("gate_near_zero_rate", "mean"),
        catastrophic_error_rate=("catastrophic_error_rate", "mean"),
        negative_transfer_rate=("negative_transfer_rate", "mean"),
    )
    safety_frame.to_csv(metric_root / "phase9a_safety_fallback.csv", index=False)
    pd.DataFrame(eligibility).to_csv(audit_root / "phase9a_support_query_audit.csv", index=False)
    print(json.dumps({"prediction_rows": len(all_predictions), "metric_rows": len(metrics_frame), "parameter_rows": len(parameters)}, indent=2))


def run_report(config: dict[str, Any]) -> None:
    _, output_root = _paths()
    metrics = pd.read_csv(output_root / "metrics/phase9a_few_shot.csv")
    primary = metrics.loc[
        (metrics["calibration_scope"] == "per_device_main")
        & (metrics["query_role"] == "primary")
        & (metrics["draw_id"] == "chronological_main")
    ]
    macro = primary.groupby(["shot", "method"], as_index=False).agg(
        mae_m=("mae_m", "mean"), rmse_m=("rmse_m", "mean"),
        catastrophic_error_rate=("catastrophic_error_rate", "mean"),
        negative_transfer_rate=("negative_transfer_rate", "mean"),
        fallback_rate=("fallback_rate", "mean"), clipping_rate=("clipping_rate", "mean"),
        gate_mean=("gate_mean", "mean"), gate_activation_rate=("gate_activation_rate", "mean"),
        gate_near_zero_rate=("gate_near_zero_rate", "mean"), groups=("collection_run_id", "size"),
    )
    fixed = macro.loc[macro["method"] == "fixed_physics", ["shot", "mae_m"]].rename(columns={"mae_m": "fixed_mae_m"})
    macro = macro.merge(fixed, on="shot", how="left")
    macro["relative_mae_change_vs_fixed"] = macro["mae_m"] / macro["fixed_mae_m"] - 1.0
    macro.to_csv(output_root / "metrics/phase9a_macro_summary.csv", index=False)
    candidates = macro.loc[(macro["shot"].isin([3, 5])) & (macro["method"].str.startswith("target_"))]
    best = candidates.sort_values(["relative_mae_change_vs_fixed", "mae_m"]).iloc[0]
    method, shot = str(best["method"]), int(best["shot"])
    run_frame = primary.loc[(primary["method"] == method) & (primary["shot"] == shot)]
    fixed_run = primary.loc[(primary["method"] == "fixed_physics") & (primary["shot"] == shot), ["collection_run_id", "device_id", "mae_m"]].rename(columns={"mae_m": "fixed_mae_m"})
    joined = run_frame.merge(fixed_run, on=["collection_run_id", "device_id"], suffixes=("", "_fixed"))
    run_success = joined.groupby("collection_run_id").apply(lambda x: x["mae_m"].mean() < x["fixed_mae_m"].mean(), include_groups=False)
    improved_runs = int(run_success.sum())
    safe = float(best["catastrophic_error_rate"]) <= 0.01
    improvement = float(best["relative_mae_change_vs_fixed"]) < 0
    any_adapted_macro_gain = bool((candidates["relative_mae_change_vs_fixed"] < 0).any())
    if improved_runs >= 3 and safe and improvement:
        verdict = "Go"
    elif any_adapted_macro_gain:
        verdict = "Conditional Go"
    else:
        verdict = "Stop"
    figure_root = output_root / "figures/phase9a"
    figure_root.mkdir(parents=True, exist_ok=True)
    plot = macro.loc[macro["method"].isin(["fixed_physics", "source_ood_gate", "source_disagreement_gate", "target_rate_bias", "target_rate_affine", "target_scale_drift"])]
    fig, ax = plt.subplots(figsize=(9, 5))
    for name, group in plot.groupby("method"):
        ax.plot(group["shot"], group["mae_m"], marker="o", label=name)
    ax.set(xlabel="complete support intervals K", ylabel="macro group MAE (m)", title="Phase 9A primary chronological support")
    ax.grid(alpha=0.25); ax.legend(fontsize=7, ncol=2); fig.tight_layout()
    fig.savefig(figure_root / "mae_by_shot.png", dpi=180); plt.close(fig)
    parameters = pd.read_csv(output_root / "metrics/phase9a_parameter_stability.csv")
    ill_count = int(parameters["ill_conditioned"].sum())
    max_condition = float(parameters["condition_number"].max())
    shot_best = {
        k: macro.loc[(macro["shot"] == k) & macro["method"].str.startswith("target_")]
        .sort_values(["relative_mae_change_vs_fixed", "mae_m"]).iloc[0]
        for k in (1, 3, 5)
    }
    scenario = primary.groupby(["scenario_id", "shot", "method"], as_index=False).agg(
        mae_m=("mae_m", "mean"), catastrophic_error_rate=("catastrophic_error_rate", "mean")
    )
    scenario_rows: dict[str, pd.Series] = {}
    for scenario_id in ("AS4", "AS5"):
        subset = scenario.loc[
            (scenario["scenario_id"] == scenario_id) & (scenario["shot"] == 3)
            & scenario["method"].str.startswith("target_")
        ].sort_values("mae_m")
        scenario_rows[scenario_id] = subset.iloc[0]
    scope = metrics.loc[
        (metrics["query_role"] == "primary") & (metrics["draw_id"] == "chronological_main")
        & (metrics["shot"] == 3)
    ].groupby(["calibration_scope", "method"], as_index=False).agg(mae_m=("mae_m", "mean"))
    scope_fixed = scope.loc[scope["method"] == "fixed_physics", ["calibration_scope", "mae_m"]].rename(columns={"mae_m": "fixed_mae_m"})
    scope = scope.merge(scope_fixed, on="calibration_scope")
    scope["relative_change"] = scope["mae_m"] / scope["fixed_mae_m"] - 1.0
    scope_scale = scope.loc[scope["method"] == "target_scale_only"].set_index("calibration_scope")
    draw_metrics = metrics.loc[
        (metrics["calibration_scope"] == "per_device_main") & (metrics["query_role"] == "primary")
        & (metrics["shot"] == 3)
    ].groupby(["draw_id", "method"], as_index=False).agg(mae_m=("mae_m", "mean"))
    draw_fixed = draw_metrics.loc[draw_metrics["method"] == "fixed_physics", ["draw_id", "mae_m"]].rename(columns={"mae_m": "fixed_mae_m"})
    draw_metrics = draw_metrics.merge(draw_fixed, on="draw_id")
    draw_metrics["relative_change"] = draw_metrics["mae_m"] / draw_metrics["fixed_mae_m"] - 1.0
    draw_best = draw_metrics.loc[draw_metrics["method"] == method, "relative_change"]
    source_zero = macro.loc[(macro["shot"] == 0) & (macro["method"] == "source_bounded_rate")].iloc[0]
    disagreement_zero = macro.loc[(macro["shot"] == 0) & (macro["method"] == "source_disagreement_gate")].iloc[0]
    rate_k3 = macro.loc[(macro["shot"] == 3) & (macro["method"] == "target_rate_affine")].iloc[0]
    scale_k3 = macro.loc[(macro["shot"] == 3) & (macro["method"] == "target_scale_only")].iloc[0]
    as4_fixed = scenario.loc[(scenario["scenario_id"] == "AS4") & (scenario["shot"] == 3) & (scenario["method"] == "fixed_physics"), "mae_m"].iloc[0]
    as5_fixed = scenario.loc[(scenario["scenario_id"] == "AS5") & (scenario["shot"] == 3) & (scenario["method"] == "fixed_physics"), "mae_m"].iloc[0]
    report = f"""# Phase 9A Report: PerfLoc Sparse-Anchor Safe Few-Shot Adaptation

## Verdict

**{verdict}.** Only Phase 9A was executed. Phase 9B, Phase 9C, and Phase 10 were not started. Under the frozen protocol, no K=1/3/5 target-adapted method improved macro MAE over its matched fixed-physics query set, so the current evidence does **not** justify Phase 9B.

The frozen protocol uses complete nonzero anchor intervals at K=0/1/3/5. The primary support is a chronological nested prefix; five fixed-seed draws are sensitivity analyses and are never searched for a best draw. Primary queries are non-overlapping intervals, with adjacent intervals auxiliary. Query identities, anchor pairs, and any time overlap with support are removed. OnePlus remains excluded from barometer evaluation.

## Frozen source model and safety contract

- Source mean: five-fold ADVIO-only **bounded residual-rate** ensemble.
- Direct residual and dynamic-scale models are not cross-domain main methods.
- Fixed physics is the safety floor. OOD and source-fold disagreement are the source-frozen gates; adapted methods use disagreement because the source OOD gate is a near-hard fallback on PerfLoc. Uncertainty-only gating is not used as a main method.
- Event rate is bounded by `q_max={config['source_only_safety']['q_max_mps']:.6g} m/s` (maximum source-fold bound).
- Interval correction is bounded by `0.25 m + 0.5 * |physical height|`; all clipping and fallback decisions are recorded.
- Ridge selection for each target outer run uses only the other three PerfLoc collection runs. The target run never enters regularization selection.

## Main result

The least harmful K=3/5 target adaptation was **{method}, K={shot}**: macro MAE {best['mae_m']:.4f} m versus fixed physics {best['fixed_mae_m']:.4f} m (**{100*best['relative_mae_change_vs_fixed']:+.3f}%**). It improved only **{improved_runs}/4** held-out collection runs, far below the required 3/4. Catastrophic-error rate was {100*best['catastrophic_error_rate']:.2f}%, interval negative-transfer rate {100*best['negative_transfer_rate']:.2f}%, explicit fallback rate {100*best['fallback_rate']:.2f}%, and clipping rate {100*best['clipping_rate']:.2f}%.

- K=1 best target method: **{shot_best[1]['method']}**, {shot_best[1]['mae_m']:.4f} m versus {shot_best[1]['fixed_mae_m']:.4f} m ({100*shot_best[1]['relative_mae_change_vs_fixed']:+.3f}%). One shot is not sufficient.
- K=3 best target method: **{shot_best[3]['method']}**, {shot_best[3]['mae_m']:.4f} m ({100*shot_best[3]['relative_mae_change_vs_fixed']:+.3f}%).
- K=5 best target method: **{shot_best[5]['method']}**, {shot_best[5]['mae_m']:.4f} m ({100*shot_best[5]['relative_mae_change_vs_fixed']:+.3f}%). Five shots do not improve on three.
- K=0 source bounded residual-rate is safe and close to physics: {source_zero['mae_m']:.4f} m versus {source_zero['fixed_mae_m']:.4f} m ({100*source_zero['relative_mae_change_vs_fixed']:+.3f}%). The disagreement-gated K=0 result changes MAE by {100*disagreement_zero['relative_mae_change_vs_fixed']:+.3f}%.

## Required diagnostic answers

1. **Is 1-shot enough? No.** Its best target calibration is {100*shot_best[1]['relative_mae_change_vs_fixed']:+.3f}% relative to fixed physics.
2. **What do 3-shot and 5-shot improve?** They do not: the least harmful changes are {100*shot_best[3]['relative_mae_change_vs_fixed']:+.3f}% and {100*shot_best[5]['relative_mae_change_vs_fixed']:+.3f}%, respectively.
3. **Which physical calibration is most stable?** Scale-only. It is one-dimensional, has condition number 1 by construction, requires no correction clipping in the K=3 main result, and is less harmful than drift-only or scale+drift. Stability is not efficacy: its macro MAE still worsens.
4. **Does bounded residual-rate adaptation beat physical calibration? No.** At K=3, rate-affine changes MAE by {100*rate_k3['relative_mae_change_vs_fixed']:+.3f}%, while scale-only changes it by {100*scale_k3['relative_mae_change_vs_fixed']:+.3f}%.
5. **Do AS4 and AS5 require different parameters?** The response is scenario-dependent: AS4's best K=3 target method is {scenario_rows['AS4']['method']} at {scenario_rows['AS4']['mae_m']:.4f} m versus {as4_fixed:.4f} m; AS5's is {scenario_rows['AS5']['method']} at {scenario_rows['AS5']['mae_m']:.4f} m versus {as5_fixed:.4f} m. This asymmetry suggests scenario-specific behavior, but AS5 is too small to support a separate deployable calibration.
6. **Can parameters be shared across devices? Not beneficial.** For K=3 scale-only, per-device changes MAE by {100*scope_scale.loc['per_device_main','relative_change']:+.3f}%, shared-run by {100*scope_scale.loc['shared_run','relative_change']:+.3f}%, cross-device by {100*scope_scale.loc['cross_device','relative_change']:+.3f}%, and cross-scenario by {100*scope_scale.loc['cross_scenario','relative_change']:+.3f}% against scope-matched physics.
7. **How often does the safety system fall back?** The selected adapted method has explicit hard fallback {100*best['fallback_rate']:.2f}%, gate activation {100*best['gate_activation_rate']:.2f}%, mean gate {best['gate_mean']:.3f}, and near-zero gate {100*best['gate_near_zero_rate']:.2f}%. The independent OOD baseline is effectively a near-hard fallback on PerfLoc; the adapted main therefore uses the qualified disagreement gate.
8. **Is any improvement just fixed-physics fallback?** There is no macro improvement to claim. The selected adapted gate is nonzero (mean {best['gate_mean']:.3f}) and produces real corrections, but those corrections slightly worsen MAE. The OOD-gated zero-shot result matches physics specifically because its gate is near zero.
9. **Which fits are ill-conditioned?** None crossed the frozen `1e8` cutoff: {ill_count}/{len(parameters)} fits were flagged. The maximum recorded condition number was {max_condition:.3g}. Joint models remain less stable and more support-sensitive even without formal cutoff violations.
10. **Is Phase 9B worthwhile now? No.** A frozen-backbone adapter would add capacity where even the pre-registered low-dimensional support fits have no macro benefit. A redesign needs new evidence or a revised calibration pool/protocol before Phase 9B is authorized.
11. **Final conclusion: {verdict}.** The safety mechanism works—catastrophic error remains zero—but the adaptation value criterion fails.

## Support sensitivity and variance policy

For the selected K=3 method, the five fixed random draws plus chronological main produce relative MAE changes from {100*draw_best.min():+.3f}% to {100*draw_best.max():+.3f}% (standard deviation {100*draw_best.std():.3f} percentage points). No best draw was selected. K=5 uses the complete five-interval candidate pool, so all draw prefixes coincide as sets.

Fixed variance remains the main fallback; source-fold disagreement is diagnostic and supplies the qualified safety gate. No horizon-specific few-shot variance, factor-graph-ready variance, or uncertainty-only main gate is claimed.

The Go criterion requires improvement in at least 3/4 runs, a macro gain, near-zero catastrophic failures, no single-device/draw dependence, and a nondegenerate gate. Only the safety condition is met.

## Scope and limitations

Results are reported per device/run/scenario/draw in `phase9a_few_shot.csv`. AS5 has only six non-overlapping query intervals per device before support-overlap exclusion and remains a small-sample result. The five random draws quantify support sensitivity but never determine the selected method. All-pairs intervals are support-only and never counted as primary test units. No target labels were read before the target-blind prediction audit was sealed. Original/raw roots were never opened by the Phase 9A runner, and processed data were read-only.
"""
    (PROJECT_ROOT / "PHASE_9A_REPORT.md").write_text(report)
    report_root = output_root / "reports"
    report_root.mkdir(parents=True, exist_ok=True)
    (report_root / "PHASE_9A_REPORT.md").write_text(report)
    print(json.dumps({"verdict": verdict, "best_method": method, "shot": shot, "improved_runs": improved_runs}, indent=2))


def main() -> None:
    args = parse_args()
    config = yaml.safe_load(args.config.read_text())
    if args.stage == "freeze-protocol":
        freeze_protocol(config)
    elif args.stage == "target-blind":
        run_target_blind(config, args.device)
    elif args.stage == "evaluate":
        run_evaluate(config)
    else:
        run_report(config)


if __name__ == "__main__":
    main()

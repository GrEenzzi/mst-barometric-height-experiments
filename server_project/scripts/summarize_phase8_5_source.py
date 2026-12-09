#!/usr/bin/env python3
"""Rebuild deterministic Phase 8.5 source-validation indexes from run records."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    config = yaml.safe_load(
        (PROJECT_ROOT / "configs/experiments/phase8_5_domain_diagnostics.yaml").read_text()
    )
    paths = yaml.safe_load((PROJECT_ROOT / "configs/paths.yaml").read_text())
    output_root = Path(paths["output_root"])
    summary_paths = sorted(
        (output_root / "checkpoints/phase8_5").glob(
            "*/advio_outer_*/seed_*/run_summary.json"
        )
    )
    records = []
    for path in summary_paths:
        summary = json.loads(path.read_text())
        provenance = json.loads((path.parent / "provenance.json").read_text())
        snapshot = {
            "experiment_config": config,
            "resolved_run": summary,
            "provenance": provenance,
        }
        (path.parent / "config_snapshot.yaml").write_text(
            yaml.safe_dump(snapshot, sort_keys=False)
        )
        records.append(summary)
    frame = pd.DataFrame(records)
    if frame.empty:
        raise ValueError("no completed Phase 8.5 source runs")
    if "backbone" not in frame:
        frame["backbone"] = "barometer_mlp"
    frame["backbone"] = frame["backbone"].fillna("barometer_mlp")
    if "eligible_for_main_selection" not in frame:
        frame["eligible_for_main_selection"] = frame["backbone"].eq("barometer_mlp")
    frame["eligible_for_main_selection"] = frame["eligible_for_main_selection"].fillna(
        frame["backbone"].eq("barometer_mlp")
    )
    frame = frame.sort_values(["experiment", "fold"]).drop_duplicates(
        ["experiment", "fold"], keep="last"
    )
    metric_root = output_root / "metrics"
    metric_root.mkdir(parents=True, exist_ok=True)
    frame.to_csv(metric_root / "phase8_5_source_validation.csv", index=False)
    complete = frame.groupby("experiment")["fold"].nunique()
    feature_diagnostics = {str(item["name"]) for item in config["feature_diagnostics"]}
    eligible = set(frame.loc[frame["eligible_for_main_selection"], "experiment"]) - feature_diagnostics
    candidates = [
        name
        for name in complete.loc[complete == len(config["source_folds"])].index
        if name in eligible
    ]
    if not candidates:
        raise ValueError("no Barometer MLP experiment completed all frozen folds")
    ranking = (
        frame.loc[frame["experiment"].isin(candidates)]
        .groupby("experiment", as_index=False)
        .agg(
            validation_composite=("validation_composite", "mean"),
            validation_event_mae_m=("validation_event_mae_m", "mean"),
            validation_event_mae_bias_corrected_m=("validation_event_mae_bias_corrected_m", "mean"),
        )
        .sort_values(["validation_composite", "validation_event_mae_m", "experiment"])
    )
    selection = {
        "selection_domain": "ADVIO_validation_only",
        "selected_experiment": str(ranking.iloc[0]["experiment"]),
        "ranking": ranking.to_dict("records"),
        "perfloc_features_used_for_selection": False,
        "perfloc_labels_used_for_selection": False,
        "seed_count": 1,
    }
    (metric_root / "phase8_5_source_selection.json").write_text(
        json.dumps(selection, indent=2)
    )
    print(json.dumps({"completed_runs": len(frame), **selection}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

from pathlib import Path

import pandas as pd
import pytest
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PATHS_FILE = PROJECT_ROOT / "configs/paths.yaml"
if PATHS_FILE.exists():
    PATHS = yaml.safe_load(PATHS_FILE.read_text())
    OUTPUT_ROOT = Path(PATHS["output_root"])
    PROCESSED_ROOT = Path(PATHS["processed_root"])
else:
    OUTPUT_ROOT = PROJECT_ROOT / "outputs"
    PROCESSED_ROOT = PROJECT_ROOT / "data/processed"

DETAIL_PATH = OUTPUT_ROOT / "metrics/physics_interval_details.parquet"
ELIGIBILITY_PATH = OUTPUT_ROOT / "audits/phase4_data_eligibility.csv"
INTEGRITY_PATH = OUTPUT_ROOT / "audits/phase4_processed_integrity.json"

pytestmark = pytest.mark.skipif(
    not DETAIL_PATH.exists(), reason="Phase-4 real-data outputs are not present"
)


@pytest.fixture(scope="module")
def detail():
    return pd.read_parquet(DETAIL_PATH)


@pytest.fixture(scope="module")
def eligibility():
    return pd.read_csv(ELIGIBILITY_PATH)


def test_oneplus_does_not_enter_pressure_baseline(detail, eligibility):
    assert not detail["device_id"].astype(str).str.contains("OnePlus").any()
    oneplus = eligibility[
        eligibility["device_id"].astype(str).str.contains("OnePlus")
    ]
    assert len(oneplus) == 2
    assert not oneplus["has_barometer"].any()
    assert not oneplus["height_baseline_main_eligible"].any()


def test_all_pairs_are_descriptive_not_independent(detail):
    all_pairs = detail[
        (detail["dataset_id"] == "PerfLoc")
        & (detail["interval_family"] == "all_valid_anchor_pairs")
    ]
    assert len(all_pairs) > 0
    assert not all_pairs["independent_test_sample"].any()
    assert set(all_pairs["model"]) == {"hypsometric_raw"}


def test_nexus_anomalies_remain_raw_and_flagged(detail, eligibility):
    nexus = eligibility[
        (eligibility["dataset_id"] == "PerfLoc")
        & (eligibility["device_id"] == "motorola_Nexus_6_google")
    ]
    assert nexus["pressure_anomaly_count"].sum() == 4
    raw = detail[
        (detail["device_id"] == "motorola_Nexus_6_google")
        & (detail["model"] == "hypsometric_raw")
    ]
    assert raw["contains_pressure_anomaly"].any()
    canonical_anomalies = 0
    for sequence_dir in (PROCESSED_ROOT / "perfloc").glob("*motorola_Nexus_6_google"):
        barometer = pd.read_parquet(
            sequence_dir / "barometer.parquet",
            columns=["pressure_raw", "pressure_anomaly_flag"],
        )
        canonical_anomalies += int(barometer["pressure_anomaly_flag"].sum())
        assert barometer.loc[
            barometer["pressure_anomaly_flag"], "pressure_raw"
        ].notna().all()
    assert canonical_anomalies == 4


def test_event_count_and_time_duration_horizons_are_distinct(detail):
    advio = detail[
        (detail["dataset_id"] == "ADVIO")
        & (detail["model"] == "hypsometric_raw")
        & (detail["calibration_protocol"] == "fixed_constants")
    ]
    event_eight = advio[
        (advio["evaluation_protocol"] == "event_count") & (advio["horizon"] == 8)
    ]
    time_eight = advio[
        (advio["evaluation_protocol"] == "time_duration") & (advio["horizon"] == 8)
    ]
    assert len(event_eight) > 0 and len(time_eight) > 0
    assert event_eight["delta_t_s"].median() != pytest.approx(8.0, abs=0.1)
    assert (time_eight["delta_t_s"] >= 8.0).all()


def test_advio_vendor_and_candidate_annotation_policies(eligibility):
    advio_metrics = pd.read_csv(OUTPUT_ROOT / "metrics/physics_baselines_advio.csv")
    vendor = advio_metrics[
        advio_metrics["model"] == "advio_vendor_relative_altitude"
    ]
    assert len(vendor) > 0
    assert (vendor["dataset_id"] == "ADVIO").all()
    assert not advio_metrics["candidate_annotation_used"].any()
    advio_23 = eligibility[eligibility["sequence_id"] == "advio-23"]
    assert len(advio_23) == 1
    assert advio_23["height_baseline_main_eligible"].item()
    assert not advio_23["vio_used"].item()


def test_processed_tree_was_not_modified():
    import json

    integrity = json.loads(INTEGRITY_PATH.read_text())
    assert integrity["identical"]
    assert integrity["before"]["tree_sha256"] == integrity["after"]["tree_sha256"]


def test_as5_ci_uses_collection_run_clusters():
    metrics = pd.read_csv(OUTPUT_ROOT / "metrics/physics_baselines_perfloc.csv")
    row = metrics[
        (metrics["metrics_scope"] == "scenario")
        & (metrics["scenario_id"] == "AS5")
        & (metrics["interval_family"] == "non_overlapping_eval_intervals")
        & (metrics["model"] == "hypsometric_raw")
        & (metrics["calibration_protocol"] == "fixed_constants")
    ].iloc[0]
    assert row["n_observations"] == 24
    assert row["ci_cluster_count"] == 2
    assert row["ci_resamples"] == 2000

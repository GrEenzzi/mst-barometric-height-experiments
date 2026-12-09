#!/usr/bin/env python3
"""Create and hash the uncertainty protocol before outer propagation."""

from __future__ import annotations

import json
from pathlib import Path

import yaml

from gum_common import HERE, UPGRADE, read_json, sha256


def main() -> int:
    params = read_json(HERE / "input_uncertainty_parameters.json")
    frozen = yaml.safe_load((UPGRADE / "frozen_final_config.yaml").read_text())
    checkpoints = {}
    for fold_id, seeds in frozen["checkpoint_sha256"].items():
        checkpoints[fold_id] = {
            str(seed): {
                "path": f"checkpoints/focused_full/ppn_affine/{fold_id}/seed_{seed}/L0/best_checkpoint.pt",
                "sha256": digest,
            }
            for seed, digest in seeds.items()
        }
    protocol = {
        "schema_version": 1,
        "study": "GUM-compatible conditional input propagation for frozen PPN-Affine",
        "lock_rule": "created before loading outer-test features or reference values",
        "measurand": "relative height Y_i = h(t_b,i) - h(t_a,i) for a specified physical-time interval",
        "included_sources": {
            "pressure_repeatability": "fold-specific robust sigma from inner-training low-motion detrended residuals",
            "pressure_correlation": "fold-specific event-index AR(1)",
            "imu_repeatability": "fold-specific 6x6 covariance from synchronized detrended inner-training low-motion residuals",
        },
        "excluded_sources": {
            "pressure_quantization": "hardware step not unambiguously supported and empirical repeatability already contains quantization effects",
            "timestamp_accuracy": "stored representation is known but timing accuracy is not documented",
            "reference_quantity_uncertainty": "not supplied in propagation-ready form",
            "neural_parameter_uncertainty": "three seeds are fixed algorithmic replicates, not a probability distribution",
            "predictive_variance": "factor-covariance proxy, not measurement uncertainty",
        },
        "sensitivity_only_sources": {
            "atmospheric_effective_temperature": "normalized derivative and T0 +/- 1 K finite difference; no probability distribution",
        },
        "sampling_policy_descriptor": "fixed at native configured value -1",
        "pressure_distribution": "zero-mean multivariate normal with Cov(e_i,e_j)=sigma_p^2*rho^|i-j|",
        "imu_distribution": "zero-mean multivariate normal empirical component with retained 6x6 covariance",
        "timestamp_distribution": None,
        "monte_carlo": {
            "seed": 20260811,
            "samples_per_instance": 10000,
            "draw_batch": 500,
            "window_batch": 128,
            "evaluated_horizons_s": [2, 4, 8, 16],
            "reported_statistics": ["nominal", "mc_mean", "mc_bias", "standard_deviation", "q025", "q975"],
            "convergence_sample_sizes": [2000, 5000, 10000],
            "convergence_subset": "deterministic stratified 3 windows per fold and horizon",
            "convergence_criterion": "relative change from M=5000 to M=10000 <=2% for u_in and <=0.5 mm absolute for each interval endpoint in at least 95% of subset rows",
        },
        "fold_parameters": params["folds"],
        "frozen_model": {
            "config_path": "experiments/accuracy_upgrade/frozen_final_config.yaml",
            "config_sha256": sha256(UPGRADE / "frozen_final_config.yaml"),
            "model": frozen["model"],
            "method": frozen["method"],
            "loss_set": frozen["loss_set"],
            "seeds": frozen["seeds"],
            "checkpoints": checkpoints,
            "foldwise_beta_tau_dmax": {
                fold_id: item["physics_anchor"] for fold_id, item in frozen["fold_calibration"].items()
            },
        },
        "outer_reference_access": "forbidden during propagation; optional descriptive coverage only after output lock",
        "terminal_chain_propagation": "not performed because the short-term AR(1) model is not defended over full-sequence accumulation",
    }
    target = HERE / "gum_uncertainty_protocol.yaml"
    target.write_text(yaml.safe_dump(protocol, sort_keys=False, allow_unicode=False))
    digest = sha256(target)
    (HERE / "gum_uncertainty_protocol.sha256").write_text(f"{digest}  gum_uncertainty_protocol.yaml\n")
    print(digest)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

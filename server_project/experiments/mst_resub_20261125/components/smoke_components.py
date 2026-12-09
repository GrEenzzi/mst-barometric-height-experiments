"""Exercise matched restrictions, archived gradients, real views and anchor replay."""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import torch
import run_components as run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=run.DEFAULT_ARCHIVE)
    args = parser.parse_args()
    with TemporaryDirectory() as scratch:
        args.output = Path(scratch)
        args.fold = 0
        args.device = "cpu"
        base, frozen = run.setup(args)
        import component_evaluation as ev
        import models
        from common import load_folds
        from physics_anchor import apply_cumulative_anchor
        fold = load_folds()[0]
        seed = 260730
        saved = args.archive / "checkpoints/focused_full/ppn_affine/advio_outer_0/seed_260730/L0/best_checkpoint.pt"
        payload = torch.load(saved, weights_only=False, map_location="cpu")
        assert run.file_hash(saved) == frozen["checkpoint_sha256"][fold["fold_id"]][str(seed)]
        spec = payload["provenance"]["model_spec"]
        kw = dict(scalar_dim=len(ev.SCALAR_FEATURE_NAMES), event_dim=len(ev.EVENT_FEATURE_NAMES),
                  bound_m=float(payload["provenance"]["source_training_bound_m"]), ppn_config=base["ppn"])
        for variant in run.VARIANTS:
            model = run.restricted_model(models.build_model, variant, spec, **kw)
            model.load_state_dict(payload["model_state"])
            x = torch.linspace(-1., 1., 34).unsqueeze(0)
            out = model(x, None, None, torch.tensor([1.]), torch.tensor([.8]))
            out.prediction.sum().backward()
            suppressed = 1 if variant == "scale_only" else 0
            assert model.parameter_head.bias.grad[suppressed].item() == 0.
            assert model.parameter_head.bias.grad[1 - suppressed].item() != 0
        results = args.archive / "results/final_locked/advio_predictions_evaluated.parquet"
        match = [("source_fold","==","advio_outer_0"),("seed","==",seed)]
        h1 = pd.read_parquet(results,filters=match+[("sampling_view","==","native"),("event_horizon","==",1)])
        archive_pred = h1.prediction_m.copy()
        h1["prediction_m"] = h1.raw_learned_prediction_m
        anchor = ev.anchor_config_from_calibration(frozen["fold_calibration"][fold["fold_id"]])
        anchored, _ = apply_cumulative_anchor(h1, anchor)
        np.testing.assert_allclose(anchored.prediction_m, archive_pred, atol=1e-8, rtol=0.)
        raw = pd.read_parquet(args.archive / "cache/final_locked/fold_0/test_features.parquet")
        single = raw[raw.sequence_id.eq(fold["test_groups"][0]) & raw.requested_duration_s.eq(16.)]
        single = single[single.window_id.eq(single.window_id.iloc[0])]
        single = pd.concat([single, ev.random_thinning_view(single)])
        sensor = args.archive / "cache/sensors"
        features = ev.materialize_features(single, ev.SensorStore(sensor))
        full = models.build_model(spec, **kw)
        full.load_state_dict(payload["model_state"])
        norm = ev.WindowNormalizer.load(args.archive/"cache/dev/fold_0/training_normalizer.json")
        archive = pd.read_parquet(results, filters=match+[("window_id","==",single.window_id.iloc[0])])
        for view in ev.VIEWS:
            pred, _ = ev.predict(full, features, normalizer=norm, sensor_root=sensor, seed=seed,
                                 view=view, device=torch.device("cpu"), no_imu=False)
            np.testing.assert_allclose(pred.prediction_m, archive[archive.sampling_view.eq(view)].raw_learned_prediction_m,atol=1e-5,rtol=1e-5)
        print(f"Verified both branch gradients, four real-window views and {len(h1)} locked H1 predictions.")


if __name__ == "__main__":
    main()

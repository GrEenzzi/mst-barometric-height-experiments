"""PPN-Affine with an independent 6-to-8 single-layer, unidirectional IMU GRU."""
from pathlib import Path

import torch
from torch import nn

# Add the original accuracy_upgrade/scripts directory to sys.path before importing.
from models import PhysicsParameterModel


class TemporalPPNAffine(PhysicsParameterModel):
    def __init__(self, spec, ppn):
        super().__init__(
            scalar_dim=42, hidden=spec["hidden"], layers=spec["layers"], family="ppn_affine",
            scale_limit=ppn["scale_limit"], drift_limit_mps=ppn["drift_rate_limit_mps"],
            teff_log_limit=ppn["teff_log_limit"], temperature_k=ppn["reference_temperature_k"],
        )
        self.imu_gru = nn.GRU(6, 8, num_layers=1, batch_first=True, bidirectional=False)

    def forward(self, scalar, ordered_imu, physics, duration):
        if scalar.ndim != 2 or scalar.shape[1] != 34 or ordered_imu.shape != (len(scalar), 120, 6):
            raise ValueError("Expected 34 scalars plus exactly 120 chronological six-channel IMU samples per physical interval")
        # Every physical interval is resampled onto the same 120 points by the
        # archived native CNN extractor. The pressure-event mask does not apply.
        _, last = self.imu_gru(ordered_imu)
        combined = torch.cat([scalar, last[0]], dim=1)
        return super().forward(combined, None, None, physics, duration)


def build_model(spec, *, scalar_dim, event_dim, bound_m, ppn_config, force_linear_head=False):
    if (scalar_dim, spec["family"], spec["hidden"], spec["layers"]) != (34, "ppn_affine", 64, 2) or force_linear_head:
        raise ValueError("Unexpected archived PPN shape or configuration")
    model = TemporalPPNAffine(spec, ppn_config)
    count = sum(x.numel() for x in model.parameters())
    head = sum(x.numel() for x in model.variance_head.parameters())
    if count != 7747 or count - head != 7682:
        raise ValueError(f"Unexpected parameter count: {count} overall, {head} variance")
    return model


def load_model(checkpoint, device):
    metadata = torch.load(Path(checkpoint), map_location="cpu", weights_only=False)
    provenance = metadata["provenance"]
    instance = build_model(provenance["model_spec"], scalar_dim=34, event_dim=None,
                           bound_m=None, ppn_config=provenance["ppn_constants"])
    instance.load_state_dict(metadata["model_state"], strict=True)
    return instance.to(device).eval()

import torch

from barofusion.models.factorial_residual import FactorialResidualModel


def test_rate_unbounded_multiplies_raw_output_by_realized_dt():
    model = FactorialResidualModel(
        condition="rate_unbounded",
        event_feature_dim=13,
        delta_t_mean_s=2.0,
        delta_t_std_s=0.5,
        output_bound=None,
    )
    for parameter in model.parameters():
        parameter.data.zero_()
    model.backbone.residual_head[-1].bias.data.fill_(3.0)
    features = torch.zeros(1, 2, 13)
    features[..., 4] = torch.tensor([[0.0, 2.0]])
    output = model(
        imu_values=torch.zeros(1, 2, 1, 6),
        imu_mask=torch.zeros(1, 2, 1, 6, dtype=torch.bool),
        event_features=features,
        event_mask=torch.ones(1, 2, dtype=torch.bool),
    )
    assert torch.allclose(output.residual_mean, torch.tensor([[6.0, 9.0]]))

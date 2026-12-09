import torch

from barofusion.models.factorial_residual import FactorialResidualModel


def test_direct_bounded_uses_tanh_without_delta_t():
    model = FactorialResidualModel(
        condition="direct_bounded",
        event_feature_dim=13,
        delta_t_mean_s=2.0,
        delta_t_std_s=0.5,
        output_bound=0.2,
    )
    for parameter in model.parameters():
        parameter.data.zero_()
    model.backbone.residual_head[-1].bias.data.fill_(1.0)
    features = torch.zeros(1, 2, 13)
    features[..., 4] = torch.tensor([[0.0, 10.0]])
    output = model(
        imu_values=torch.zeros(1, 2, 1, 6),
        imu_mask=torch.zeros(1, 2, 1, 6, dtype=torch.bool),
        event_features=features,
        event_mask=torch.ones(1, 2, dtype=torch.bool),
    )
    expected = torch.full((1, 2), 0.2 * torch.tanh(torch.tensor(1.0)))
    assert torch.allclose(output.residual_mean, expected)

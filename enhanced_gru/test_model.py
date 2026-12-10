
"""Automated tests for the configurable traffic GRU."""

import torch

from enhanced_gru.model import TrafficGRU
from enhanced_gru.losses import masked_mae
from enhanced_gru.dataset import create_dataloaders


def test_model_initialization():
    """Verify the default model configuration."""

    model = TrafficGRU()

    assert model.input_size == 216
    assert model.hidden_size == 128
    assert model.num_layers == 2
    assert model.num_sensors == 207
    assert model.history_steps == 12
    assert model.forecast_steps == 12
    assert model.count_parameters() == 552372

    print("PASS: Default model initialization")


def test_forward_pass():
    """Verify prediction dimensions and data type."""

    model = TrafficGRU()
    X = torch.randn(64, 12, 216)

    predictions = model(X)

    assert predictions.shape == (64, 12, 207)
    assert predictions.dtype == torch.float32
    assert torch.isfinite(predictions).all()

    print("PASS: Forward propagation")


def test_ablation_configurations():
    """Verify all four temporal feature configurations."""

    configurations = [
        ("Standard GRU", 207, 548916),
        ("GRU + TOD", 209, 549684),
        ("GRU + DOW", 214, 551604),
        ("Enhanced GRU", 216, 552372),
    ]

    for name, input_size, expected_params in configurations:

        model = TrafficGRU(input_size=input_size)

        X = torch.randn(4, 12, input_size)
        predictions = model(X)

        assert predictions.shape == (4, 12, 207)
        assert torch.isfinite(predictions).all()
        assert model.count_parameters() == expected_params

        print(
            f"PASS: {name} - "
            f"{expected_params:,} parameters"
        )


def test_variable_batch_sizes():
    """Verify support for incomplete and single batches."""

    model = TrafficGRU()
    model.eval()

    with torch.no_grad():

        for batch_size in [1, 9, 44, 64]:

            X = torch.randn(batch_size, 12, 216)
            predictions = model(X)

            assert predictions.shape == (
                batch_size, 12, 207
            )

            assert torch.isfinite(predictions).all()

    print("PASS: Variable batch sizes")


def test_custom_configuration():
    """Verify configurable model dimensions."""

    model = TrafficGRU(
        input_size=10,
        hidden_size=32,
        num_layers=1,
        num_sensors=8,
        history_steps=6,
        forecast_steps=3,
        dropout=0.1,
    )

    X = torch.randn(4, 6, 10)
    predictions = model(X)

    assert predictions.shape == (4, 3, 8)
    assert model.gru.dropout == 0.0
    assert torch.isfinite(predictions).all()

    print("PASS: Custom model configuration")


def test_gradient_propagation():
    """Verify backpropagation through all parameters."""

    model = TrafficGRU()

    X = torch.randn(8, 12, 216)
    Y = torch.randn(8, 12, 207)

    mask = torch.ones(
        (8, 207), dtype=torch.bool
    )

    predictions = model(X)

    loss = masked_mae(
        predictions,
        Y,
        mask,
        scale=12.8111725,
    )

    loss.backward()

    assert torch.isfinite(loss)

    for parameter in model.parameters():

        assert parameter.grad is not None
        assert torch.isfinite(parameter.grad).all()

    assert any(
        torch.any(parameter.grad != 0).item()
        for parameter in model.parameters()
    )

    print("PASS: Gradient propagation")


def test_optimizer_update():
    """Verify that an optimizer updates model weights."""

    model = TrafficGRU()

    optimizer = torch.optim.Adam(
        model.parameters(), lr=0.001
    )

    X = torch.randn(8, 12, 216)
    Y = torch.randn(8, 12, 207)

    mask = torch.ones(
        (8, 207), dtype=torch.bool
    )

    before = [
        parameter.detach().clone()
        for parameter in model.parameters()
    ]

    optimizer.zero_grad()

    predictions = model(X)
    loss = masked_mae(predictions, Y, mask)

    loss.backward()
    optimizer.step()

    changed = any(
        not torch.equal(previous, current.detach())
        for previous, current in zip(
            before, model.parameters()
        )
    )

    assert changed

    assert all(
        torch.isfinite(parameter).all().item()
        for parameter in model.parameters()
    )

    print("PASS: Optimizer parameter update")


def test_evaluation_mode():
    """Verify deterministic evaluation with dropout disabled."""

    model = TrafficGRU()
    model.eval()

    X = torch.randn(4, 12, 216)

    with torch.no_grad():

        first = model(X)
        second = model(X)

    assert torch.allclose(first, second)
    assert not first.requires_grad

    print("PASS: Evaluation mode consistency")


def test_reproducibility():
    """Verify reproducible model initialization."""

    torch.manual_seed(42)
    first = TrafficGRU()

    torch.manual_seed(42)
    second = TrafficGRU()

    for p1, p2 in zip(
        first.parameters(), second.parameters()
    ):
        assert torch.equal(p1, p2)

    print("PASS: Reproducible initialization")


def expect_value_error(function):
    """Verify that invalid inputs raise ValueError."""

    try:
        function()
    except ValueError:
        return

    raise AssertionError("Expected ValueError.")


def test_invalid_inputs():
    """Verify model input and configuration validation."""

    model = TrafficGRU()

    expect_value_error(
        lambda: model(torch.randn(12, 216))
    )

    expect_value_error(
        lambda: model(torch.randn(4, 6, 216))
    )

    expect_value_error(
        lambda: model(torch.randn(4, 12, 207))
    )

    expect_value_error(
        lambda: TrafficGRU(hidden_size=0)
    )

    expect_value_error(
        lambda: TrafficGRU(num_layers=0)
    )

    expect_value_error(
        lambda: TrafficGRU(dropout=1.5)
    )

    print("PASS: Invalid input protection")


def test_real_dataset_integration():
    """Verify integration with the real traffic dataset."""

    train, val, test, scaler = create_dataloaders(
        batch_size=64,
        seed=42,
    )

    model = TrafficGRU(
        input_size=train.dataset.input_size
    )

    # Verify training and backpropagation.
    X, Y, mask = next(iter(train))

    predictions = model(X)

    assert predictions.shape == Y.shape
    assert torch.isfinite(predictions).all()

    loss = masked_mae(
        predictions,
        Y,
        mask,
        scale=scaler.std,
    )

    loss.backward()

    assert torch.isfinite(loss)

    assert all(
        parameter.grad is not None
        and torch.isfinite(parameter.grad).all().item()
        for parameter in model.parameters()
    )

    print(
        f"PASS: Real training batch - "
        f"MAE {loss.item():.4f} mph"
    )

    # Verify validation inference.
    model.eval()

    with torch.no_grad():

        X, Y, mask = next(iter(val))

        predictions = model(X)

        assert predictions.shape == Y.shape
        assert torch.isfinite(predictions).all()

        val_loss = masked_mae(
            predictions,
            Y,
            mask,
            scale=scaler.std,
        )

        assert torch.isfinite(val_loss)

    print(
        f"PASS: Real validation batch - "
        f"MAE {val_loss.item():.4f} mph"
    )

    # Verify inference on unlabeled test data.
    with torch.no_grad():

        X = next(iter(test))
        predictions = model(X)

        assert predictions.shape == (64, 12, 207)
        assert torch.isfinite(predictions).all()

        predictions_mph = scaler.inverse_transform(
            predictions.cpu().numpy()
        )

        assert torch.isfinite(
            torch.from_numpy(predictions_mph)
        ).all()

    print("PASS: Real test batch inference")


if __name__ == "__main__":

    torch.manual_seed(42)

    print("\nTesting traffic GRU models...\n")

    test_model_initialization()
    test_forward_pass()
    test_ablation_configurations()
    test_variable_batch_sizes()
    test_custom_configuration()
    test_gradient_propagation()
    test_optimizer_update()
    test_evaluation_mode()
    test_reproducibility()
    test_invalid_inputs()
    test_real_dataset_integration()

    print("\nAll GRU model tests passed.")

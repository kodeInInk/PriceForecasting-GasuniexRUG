"""
Unit tests for model implementations like FFN.
"""

import torch
from src.models.FFN import FFN
import pytest


@pytest.mark.parametrize(
    "input_size,hidden_size,output_size,num_layers",
    [
        (4, 8, 2, 2),
        (10, 16, 5, 3),
        (3, 3, 1, 0),
    ],
)
def test_ffn_forward_shape(input_size, hidden_size, output_size, num_layers):
    """Test that FFN forward returns correct output shape."""
    model = FFN(input_size, hidden_size, output_size, num_layers)
    x = torch.randn(7, input_size)
    out = model(x)
    assert out.shape == (7, output_size)


def test_ffn_forward_runs():
    """Test that FFN forward runs without error and outputs tensor."""
    model = FFN(5, 10, 2)
    x = torch.randn(3, 5)
    out = model(x)
    assert isinstance(out, torch.Tensor)


def test_ffn_layers_count():
    """Test that FFN builds correct number of layers."""
    input_size, hidden_size, output_size, num_layers = 6, 12, 3, 4
    model = FFN(input_size, hidden_size, output_size, num_layers)
    # 1 input layer + num_layers hidden layers + 1 output layer
    linear_layers = [m for m in model.layers if isinstance(m, torch.nn.Linear)]
    assert len(linear_layers) == 1 + num_layers + 1


def test_ffn_invalid_input_size():
    """Test that FFN raises error on invalid input shape."""
    model = FFN(5, 8, 2)
    x = torch.randn(4, 3)  # Wrong input size
    with pytest.raises(RuntimeError):
        model(x)


def test_ffn_repr_and_str():
    """Test that FFN has a valid string representation."""
    model = FFN(2, 4, 1)
    assert isinstance(repr(model), str)
    assert isinstance(str(model), str)


import numpy as np
import pytest

from core import Tensor, Parameter
from core.nn import Linear


def test_linear_initialization():
    layer = Linear(3, 2)

    assert layer.weight.shape == (3, 2)
    assert layer.bias.shape == (2,)

    assert isinstance(layer.weight, Parameter)
    assert isinstance(layer.bias, Parameter)


def test_linear_without_bias():
    layer = Linear(3, 2, bias=False)

    assert layer.weight.shape == (3, 2)
    assert layer.bias is None

    params = list(layer.parameters())
    assert len(params) == 1


def test_linear_parameters_registration():
    layer = Linear(3, 2)

    params = list(layer.parameters())

    assert len(params) == 2
    assert layer.weight in params
    assert layer.bias in params


def test_linear_forward():
    layer = Linear(2, 2)

    # Set deterministic parameters.
    layer.weight.data[:] = np.array([
        [1.0, 2.0],
        [3.0, 4.0]
    ])

    layer.bias.data[:] = np.array([0.5, 1.0])

    x = Tensor([
        [1.0, 2.0],
        [3.0, 4.0]
    ])

    output = layer(x)

    expected = np.array([
        [7.5, 11.0],
        [15.5, 23.0]
    ])

    np.testing.assert_allclose(output.data, expected)


def test_linear_backward():
    layer = Linear(2, 3)

    x = Tensor([
        [1.0, 2.0],
        [3.0, 4.0]
    ])

    output = layer(x)
    loss = output.sum()

    loss.backward()

    assert x.grad is not None
    assert layer.weight.grad is not None
    assert layer.bias.grad is not None

    assert x.grad.shape == (2, 2)
    assert layer.weight.grad.shape == (2, 3)
    assert layer.bias.grad.shape == (3,)


def test_linear_multiple_batches():
    layer = Linear(4, 3)

    x = Tensor(np.random.randn(5, 4))

    output = layer(x)

    assert output.shape == (5, 3)


def test_linear_invalid_input_features():
    layer = Linear(4, 3)

    x = Tensor(np.random.randn(5, 6))

    with pytest.raises(ValueError):
        layer(x)


def test_linear_rejects_non_tensor():
    layer = Linear(4, 3)

    with pytest.raises(TypeError):
        layer([[1.0, 2.0, 3.0, 4.0]])


def test_linear_rejects_vector_input():
    layer = Linear(4, 3)

    x = Tensor([1.0, 2.0, 3.0, 4.0])

    with pytest.raises(ValueError):
        layer(x)

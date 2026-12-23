
import numpy as np
import pytest

from core import Tensor
from core.nn import ReLU


def test_relu_forward():
    relu = ReLU()

    x = Tensor([
        [-2.0, -1.0, 0.0, 1.0, 2.0]
    ])

    output = relu(x)

    expected = np.array([
        [0.0, 0.0, 0.0, 1.0, 2.0]
    ])

    np.testing.assert_allclose(output.data, expected)


def test_relu_backward():
    relu = ReLU()

    x = Tensor([
        [-2.0, -1.0, 0.0, 1.0, 2.0]
    ])

    output = relu(x)
    output.sum().backward()

    expected = np.array([
        [0.0, 0.0, 0.0, 1.0, 1.0]
    ])

    np.testing.assert_allclose(x.grad.data, expected)


def test_relu_preserves_shape():
    relu = ReLU()

    x = Tensor(np.random.randn(3, 4, 5))

    output = relu(x)

    assert output.shape == x.shape


def test_relu_rejects_non_tensor():
    relu = ReLU()

    with pytest.raises(TypeError):
        relu([1.0, -2.0, 3.0])


def test_relu_without_gradient():
    relu = ReLU()

    x = Tensor([-1.0, 2.0], requires_grad=False)

    output = relu(x)

    assert output.requires_grad is False
    assert output.creator is None



import numpy as np
import pytest

from core.tensor import Tensor
from core.operations import Tanh, Softmax


# -------------------------
# Tanh Tests
# -------------------------

def test_tanh_forward():
    x = Tensor([-2.0, -1.0, 0.0, 1.0, 2.0])

    output = Tanh.apply(x)

    expected = np.tanh(x.data)

    np.testing.assert_allclose(output.data, expected)


def test_tanh_backward():
    x = Tensor([-2.0, -1.0, 0.0, 1.0, 2.0])

    output = Tanh.apply(x)
    output.sum().backward()

    expected = 1.0 - np.tanh(x.data) ** 2

    np.testing.assert_allclose(x.grad.data, expected)


def test_tanh_output_range():
    x = Tensor(np.linspace(-10, 10, 100))

    output = Tanh.apply(x)

    assert np.all(output.data >= -1.0)
    assert np.all(output.data <= 1.0)


def test_tanh_preserves_shape():
    x = Tensor(np.random.randn(3, 4, 5))

    output = Tanh.apply(x)

    assert output.shape == x.shape


def test_tanh_without_gradient():
    x = Tensor([1.0, 2.0], requires_grad=False)

    output = Tanh.apply(x)

    assert output.requires_grad is False
    assert output.creator is None


# -------------------------
# Softmax Tests
# -------------------------

def test_softmax_forward():
    x = Tensor([
        [1.0, 2.0, 3.0],
        [2.0, 1.0, 0.0]
    ])

    output = Softmax(axis=1)(x)

    shifted = x.data - np.max(x.data, axis=1, keepdims=True)
    exp_x = np.exp(shifted)

    expected = exp_x / np.sum(exp_x, axis=1, keepdims=True)

    np.testing.assert_allclose(output.data, expected)


def test_softmax_probability_sum():
    x = Tensor(np.random.randn(4, 5))

    output = Softmax(axis=1)(x)

    row_sums = np.sum(output.data, axis=1)

    np.testing.assert_allclose(
        row_sums,
        np.ones(4)
    )


def test_softmax_backward():
    x = Tensor([
        [1.0, 2.0, 3.0],
        [2.0, 1.0, 0.0]
    ])

    weights = Tensor([
        [0.5, 1.0, 2.0],
        [1.5, 0.5, 1.0]
    ])

    output = Softmax(axis=1)(x)

    loss = (output * weights).sum()

    loss.backward()

    y = output.data

    dot = np.sum(
        weights.data * y,
        axis=1,
        keepdims=True
    )

    expected = y * (weights.data - dot)

    np.testing.assert_allclose(
        x.grad.data,
        expected
    )


def test_softmax_last_axis():
    x = Tensor(np.random.randn(2, 3, 4))

    output = Softmax()(x)

    assert output.shape == (2, 3, 4)

    sums = output.data.sum(axis=-1)

    np.testing.assert_allclose(sums, np.ones((2, 3)))


def test_softmax_axis_zero():
    x = Tensor(np.random.randn(3, 4))

    output = Softmax(axis=0)(x)

    sums = output.data.sum(axis=0)

    np.testing.assert_allclose(sums, np.ones(4))


def test_softmax_numerical_stability():
    x = Tensor([
        [1000.0, 1001.0, 1002.0],
        [-1000.0, -1001.0, -1002.0]
    ])

    output = Softmax(axis=1)(x)

    assert np.all(np.isfinite(output.data))

    np.testing.assert_allclose(
        output.data.sum(axis=1),
        np.ones(2)
    )


def test_softmax_preserves_shape():
    x = Tensor(np.random.randn(2, 3, 4))

    output = Softmax(axis=-1)(x)

    assert output.shape == x.shape


def test_softmax_invalid_axis():
    x = Tensor(np.random.randn(2, 3))

    with pytest.raises(ValueError):
        Softmax(axis=5)(x)


def test_softmax_without_gradient():
    x = Tensor([1.0, 2.0, 3.0], requires_grad=False)

    output = Softmax.apply(x)

    assert output.requires_grad is False
    assert output.creator is None


# -------------------------
# Higher-Order Gradient Tests
# -------------------------

def test_tanh_second_derivative():
    x = Tensor(0.5)

    y = Tanh.apply(x)
    y.backward(create_graph=True)

    first_derivative = x.grad

    x.zero_grad()
    first_derivative.backward()

    expected = (
        -2.0
        * np.tanh(0.5)
        * (1.0 - np.tanh(0.5) ** 2)
    )

    np.testing.assert_allclose(
        x.grad.data,
        expected
    )


def test_softmax_second_derivative():
    x = Tensor([0.5, 1.0, 1.5])

    weights = Tensor([1.0, 2.0, 3.0])

    output = Softmax()(x)
    loss = (output * weights).sum()

    loss.backward(create_graph=True)

    first_derivative = x.grad

    x.zero_grad()

    first_derivative.sum().backward()

    assert x.grad is not None
    assert np.all(np.isfinite(x.grad.data))

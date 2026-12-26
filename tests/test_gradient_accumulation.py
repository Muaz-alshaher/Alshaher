
import numpy as np

from core.tensor import Tensor
from core.operations import MatMul

def test_gradient_accumulation_from_multiple_backward_calls():
    x = Tensor(3.0)

    y1 = x ** 2
    y2 = x * 4.0

    y1.backward()
    y2.backward()

    # dy1/dx = 2*x = 6
    # dy2/dx = 4
    # accumulated gradient = 10
    assert np.isclose(x.grad, 10.0)


def test_gradient_accumulation_with_shared_input():
    x = Tensor(2.0)

    a = x * 3.0
    b = x * 5.0

    loss = a + b
    loss.backward()

    # dloss/dx = 3 + 5 = 8
    assert np.isclose(x.grad, 8.0)


def test_gradient_accumulation_with_shared_subgraph():
    x = Tensor(2.0)

    shared = x ** 2
    loss = shared + shared

    loss.backward()

    # dloss/dx = 2*x + 2*x = 8
    assert np.isclose(x.grad, 8.0)


def test_zero_grad_resets_accumulated_gradient():
    x = Tensor(2.0)

    (x ** 2).backward()
    assert np.isclose(x.grad, 4.0)

    x.zero_grad()
    assert x.grad is None

    (x * 3.0).backward()
    assert np.isclose(x.grad, 3.0)


def test_gradient_accumulation_with_non_scalar_output():
    x = Tensor([1.0, 2.0, 3.0])

    y = x * 2.0

    y.backward(
        gradient=np.array([1.0, 1.0, 1.0]),
        retain_graph=True
    )

    y.backward(
        gradient=np.array([2.0, 2.0, 2.0]),
        retain_graph=False
    )

    np.testing.assert_allclose(
        x.grad,
        [6.0, 6.0, 6.0]
    )

def numerical_gradient_array(func, value, eps=1e-5):
    """
    Compute numerical gradients for every element
    using central finite differences.
    """
    value = np.asarray(value, dtype=np.float64)
    gradient = np.zeros_like(value)

    for index in np.ndindex(value.shape):
        original = value[index]

        value[index] = original + eps
        f_plus = func(value.copy())

        value[index] = original - eps
        f_minus = func(value.copy())

        value[index] = original

        gradient[index] = (f_plus - f_minus) / (2 * eps)

    return gradient


def test_gradient_check_elementwise_operations():
    x_value = np.array([0.5, 1.5, 2.5])

    x = Tensor(x_value.copy())

    loss = (x * x + 3.0 * x).sum()
    loss.backward()

    numerical = numerical_gradient_array(
        lambda value: np.sum(value * value + 3.0 * value),
        x_value.copy()
    )

    np.testing.assert_allclose(
        x.grad,
        numerical,
        rtol=1e-4,
        atol=1e-5
    )


def test_gradient_check_matmul():
    x_value = np.array([
        [1.0, 2.0],
        [3.0, 4.0]
    ])

    w_value = np.array([
        [0.5],
        [1.5]
    ])

    x = Tensor(x_value.copy())
    w = Tensor(w_value.copy())

    loss = MatMul.apply(x, w).sum()
    loss.backward()

    numerical_x = numerical_gradient_array(
        lambda value: np.sum(value @ w_value),
        x_value.copy()
    )

    numerical_w = numerical_gradient_array(
        lambda value: np.sum(x_value @ value),
        w_value.copy()
    )

    np.testing.assert_allclose(
        x.grad,
        numerical_x,
        rtol=1e-4,
        atol=1e-5
    )

    np.testing.assert_allclose(
        w.grad,
        numerical_w,
        rtol=1e-4,
        atol=1e-5
    )


def test_gradient_check_broadcasting():
    x_value = np.array([
        [1.0, 2.0, 3.0],
        [4.0, 5.0, 6.0]
    ])

    bias_value = np.array([0.5, 1.0, 1.5])

    x = Tensor(x_value.copy())
    bias = Tensor(bias_value.copy())

    loss = ((x + bias) ** 2).sum()
    loss.backward()

    numerical_x = numerical_gradient_array(
        lambda value: np.sum((value + bias_value) ** 2),
        x_value.copy()
    )

    numerical_bias = numerical_gradient_array(
        lambda value: np.sum((x_value + value) ** 2),
        bias_value.copy()
    )

    np.testing.assert_allclose(
        x.grad,
        numerical_x,
        rtol=1e-4,
        atol=1e-5
    )

    np.testing.assert_allclose(
        bias.grad,
        numerical_bias,
        rtol=1e-4,
        atol=1e-5
    )

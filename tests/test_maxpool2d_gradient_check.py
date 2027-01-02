
import numpy as np
import pytest

from core.tensor import Tensor
from core.nn.maxpool2d import MaxPool2d


def numerical_gradient(loss_function, x, epsilon=1e-6):
    """
    Calculate numerical gradients using central differences.
    """
    numerical_grad = np.zeros_like(x, dtype=np.float64)

    for index in np.ndindex(x.shape):
        original_value = x[index]

        x[index] = original_value + epsilon
        loss_plus = loss_function(x)

        x[index] = original_value - epsilon
        loss_minus = loss_function(x)

        x[index] = original_value

        numerical_grad[index] = (
            loss_plus - loss_minus
        ) / (2.0 * epsilon)

    return numerical_grad


def check_maxpool_gradient(
    input_data,
    kernel_size,
    stride=None,
    padding=0,
    epsilon=1e-6,
    atol=1e-5,
    rtol=1e-4,
):
    """
    Compare analytical and numerical gradients.
    """

    # Analytical gradient
    x = Tensor(
        input_data.copy(),
        requires_grad=True,
    )

    pool = MaxPool2d(
        kernel_size=kernel_size,
        stride=stride,
        padding=padding,
    )

    output = pool(x)
    loss = output.sum()

    loss.backward()

    analytical_grad = x.grad.copy()

    # Numerical gradient
    def loss_function(data):
        tensor = Tensor(
            data,
            requires_grad=False,
        )

        result = pool(tensor)

        return np.sum(result.data)

    numerical_grad = numerical_gradient(
        loss_function,
        input_data.copy(),
        epsilon=epsilon,
    )

    np.testing.assert_allclose(
        analytical_grad,
        numerical_grad,
        atol=atol,
        rtol=rtol,
        err_msg=(
            "MaxPool2d analytical gradients "
            "do not match numerical gradients."
        ),
    )

    return analytical_grad, numerical_grad


def test_maxpool_gradient_non_overlapping():
    rng = np.random.default_rng(42)

    x = rng.normal(size=(1, 2, 4, 4))

    check_maxpool_gradient(
        x,
        kernel_size=2,
        stride=2,
    )


def test_maxpool_gradient_overlapping():
    rng = np.random.default_rng(123)

    x = rng.normal(size=(1, 2, 4, 4))

    check_maxpool_gradient(
        x,
        kernel_size=2,
        stride=1,
    )


def test_maxpool_gradient_with_padding():
    rng = np.random.default_rng(456)

    x = rng.normal(size=(1, 2, 3, 3))

    check_maxpool_gradient(
        x,
        kernel_size=2,
        stride=1,
        padding=1,
    )


def test_maxpool_gradient_multiple_batches():
    rng = np.random.default_rng(789)

    x = rng.normal(size=(3, 2, 4, 4))

    check_maxpool_gradient(
        x,
        kernel_size=2,
        stride=2,
    )


def test_maxpool_gradient_rectangular_kernel():
    rng = np.random.default_rng(999)

    x = rng.normal(size=(2, 3, 4, 5))

    check_maxpool_gradient(
        x,
        kernel_size=(2, 3),
        stride=(1, 2),
    )

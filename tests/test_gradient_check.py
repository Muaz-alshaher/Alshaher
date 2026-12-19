
import numpy as np

from core.tensor import Tensor


def numerical_gradient(func, value, eps=1e-5):

    f_plus = func(value + eps)
    f_minus = func(value - eps)

    return (f_plus - f_minus) / (2 * eps)


def build_graph(x_value, y_value):

    x = Tensor(x_value)
    y = Tensor(y_value)

    # u = x*y + x
    u = x * y + x

    # f = u^2 - y
    output = u ** 2 - y

    return x, y, output


def test_gradient_check_x():

    x_value = 1.5
    y_value = 2.0

    x, y, output = build_graph(x_value, y_value)

    output.backward()

    numerical_grad = numerical_gradient(
        lambda value: (value * y_value + value) ** 2 - y_value,
        x_value
    )

    assert np.isclose(
        x.grad,
        numerical_grad,
        rtol=1e-4,
        atol=1e-5
    )


def test_gradient_check_y():

    x_value = 1.5
    y_value = 2.0

    x, y, output = build_graph(x_value, y_value)

    output.backward()

    numerical_grad = numerical_gradient(
        lambda value: (x_value * value + x_value) ** 2 - value,
        y_value
    )

    assert np.isclose(
        y.grad,
        numerical_grad,
        rtol=1e-4,
        atol=1e-5
    )

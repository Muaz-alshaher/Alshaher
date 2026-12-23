
import numpy as np

from core.tensor import Tensor


def test_second_derivative_of_cube():
    x = Tensor(2.0)

    y = x ** 3

    # First derivative
    y.backward(create_graph=True)

    assert isinstance(x.grad, Tensor)
    assert np.isclose(x.grad.data, 12.0)

    # Second derivative
    first_derivative = x.grad

    x.zero_grad()

    first_derivative.backward()

    assert np.isclose(x.grad.data, 12.0)

def test_second_derivative_with_sum():
    x = Tensor([2.0, 3.0])

    y = (x ** 3).sum()

    y.backward(create_graph=True)

    # dy/dx = [3*x^2] = [12, 27]
    assert isinstance(x.grad, Tensor)
    np.testing.assert_allclose(
        x.grad.data,
        [12.0, 27.0]
    )

    first_derivative_sum = x.grad.sum()

    x.zero_grad()

    first_derivative_sum.backward()

    # d/dx sum(3*x^2) = [6*x] = [12, 18]
    np.testing.assert_allclose(
        x.grad.data,
        [12.0, 18.0]
    )
def test_second_derivative_with_variable_power():
    x = Tensor(2.0)
    p = Tensor(3.0)

    y = x ** p

    y.backward(create_graph=True)

    # dy/dx = p * x^(p-1) = 12
    first_derivative = x.grad

    assert np.isclose(first_derivative.data, 12.0)

    x.zero_grad()

    first_derivative.backward()

    # d²y/dx² = p * (p-1) * x^(p-2) = 12
    assert np.isclose(x.grad, 12.0)
def test_mixed_derivative_variable_power():
    x = Tensor(2.0)
    p = Tensor(3.0)

    y = x ** p
    y.backward(create_graph=True)

    first_derivative = p.grad

    assert np.isclose(
        first_derivative.data,
        8.0 * np.log(2.0)
    )

    # Clear accumulated gradients without destroying the graph.
    x.zero_grad()
    p.zero_grad()

    first_derivative.backward()

    expected = (2.0 ** 2) * (3.0 * np.log(2.0) + 1.0)

    assert np.isclose(x.grad.data, expected)
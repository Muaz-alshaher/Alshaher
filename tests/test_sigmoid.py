
import numpy as np

from core.tensor import Tensor
from core.operations import Sigmoid


def test_sigmoid_forward():
    x = Tensor([-2.0, -1.0, 0.0, 1.0, 2.0])

    output = Sigmoid.apply(x)

    expected = 1.0 / (1.0 + np.exp(-x.data))

    np.testing.assert_allclose(
        output.data,
        expected,
        rtol=1e-7
    )


def test_sigmoid_backward():
    x = Tensor([-2.0, -1.0, 0.0, 1.0, 2.0])

    output = Sigmoid.apply(x)
    output.sum().backward()

    y = 1.0 / (1.0 + np.exp(-x.data))
    expected = y * (1.0 - y)

    np.testing.assert_allclose(
        x.grad.data,
        expected
    )


def test_sigmoid_output_range():
    x = Tensor(np.linspace(-10, 10, 100))

    output = Sigmoid.apply(x)

    assert np.all(output.data >= 0)
    assert np.all(output.data <= 1)


def test_sigmoid_preserves_shape():
    x = Tensor(np.random.randn(3, 4, 5))

    output = Sigmoid.apply(x)

    assert output.shape == x.shape


def test_sigmoid_extreme_values():
    x = Tensor([-1000.0, 1000.0])

    output = Sigmoid.apply(x)

    expected = np.array([0.0, 1.0])

    np.testing.assert_allclose(output.data, expected)


def test_sigmoid_without_gradient():
    x = Tensor([1.0, 2.0], requires_grad=False)

    output = Sigmoid.apply(x)

    assert output.requires_grad is False
    assert output.creator is None


def test_sigmoid_second_derivative():
    x = Tensor(0.5)

    y = Sigmoid.apply(x)
    y.backward(create_graph=True)

    first_derivative = x.grad

    x.zero_grad()

    first_derivative.backward()

    sigmoid_value = 1.0 / (1.0 + np.exp(-0.5))

    expected = (
        sigmoid_value
        * (1.0 - sigmoid_value)
        * (1.0 - 2.0 * sigmoid_value)
    )

    np.testing.assert_allclose(
        x.grad.data,
        expected,
        rtol=1e-7
    )

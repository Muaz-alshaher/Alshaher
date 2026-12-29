import numpy as np

from core.tensor import Tensor
from core.operations import SelectTime, StackTime


def test_select_time_create_graph():
    x = Tensor(
        np.array([
            [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]],
            [[7.0, 8.0], [9.0, 10.0], [11.0, 12.0]]
        ]),
        requires_grad=True
    )

    index = Tensor(1, requires_grad=False)

    output = SelectTime.apply(x, index)

    output.sum().backward(create_graph=True)

    assert x.grad is not None
    assert isinstance(x.grad, Tensor)

    expected = np.zeros_like(x.data)
    expected[:, 1, :] = 1.0

    np.testing.assert_array_equal(
        x.grad.data,
        expected
    )


def test_stack_time_create_graph():
    x1 = Tensor(
        [[1.0, 2.0], [3.0, 4.0]],
        requires_grad=True
    )

    x2 = Tensor(
        [[5.0, 6.0], [7.0, 8.0]],
        requires_grad=True
    )

    output = StackTime.apply(x1, x2)

    output.sum().backward(create_graph=True)

    assert isinstance(x1.grad, Tensor)
    assert isinstance(x2.grad, Tensor)

    np.testing.assert_array_equal(
        x1.grad.data,
        np.ones_like(x1.data)
    )

    np.testing.assert_array_equal(
        x2.grad.data,
        np.ones_like(x2.data)
    )


def test_select_time_second_order_gradient():
    x = Tensor(
        np.random.randn(2, 3, 4),
        requires_grad=True
    )

    index = Tensor(1, requires_grad=False)

    output = SelectTime.apply(x, index)

    output.sum().backward(create_graph=True)

    first_grad = x.grad

    assert isinstance(first_grad, Tensor)

    expected = np.zeros_like(x.data)
    expected[:, 1, :] = 1.0

    np.testing.assert_array_equal(
        first_grad.data,
        expected
    )

    # SelectTime is a linear operation.
    # Its second derivative is zero.
    assert first_grad.requires_grad is False
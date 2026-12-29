import numpy as np
import pytest

from core.operations import StackTime
from core.tensor import Tensor

def test_stack_time_forward():
    x1 = Tensor(np.random.randn(2, 4), requires_grad=True)
    x2 = Tensor(np.random.randn(2, 4), requires_grad=True)
    x3 = Tensor(np.random.randn(2, 4), requires_grad=True)

    output = StackTime.apply(x1, x2, x3)

    assert output.shape == (2, 3, 4)

    expected = np.stack(
        [x1.data, x2.data, x3.data],
        axis=1
    )

    np.testing.assert_array_equal(output.data, expected)
def test_stack_time_backward():
    x1 = Tensor(np.random.randn(2, 4), requires_grad=True)
    x2 = Tensor(np.random.randn(2, 4), requires_grad=True)
    x3 = Tensor(np.random.randn(2, 4), requires_grad=True)

    output = StackTime.apply(x1, x2, x3)

    gradient = np.random.randn(2, 3, 4)

    output.backward(gradient=gradient)

    np.testing.assert_array_equal(
        x1.grad,
        gradient[:, 0, :]
    )

    np.testing.assert_array_equal(
        x2.grad,
        gradient[:, 1, :]
    )

    np.testing.assert_array_equal(
        x3.grad,
        gradient[:, 2, :]
    )
def test_stack_time_gradient_accumulation():
    x1 = Tensor(np.random.randn(2, 4), requires_grad=True)
    x2 = Tensor(np.random.randn(2, 4), requires_grad=True)

    output = StackTime.apply(x1, x2)

    output.sum().backward()

    np.testing.assert_array_equal(
        x1.grad,
        np.ones_like(x1.data)
    )

    np.testing.assert_array_equal(
        x2.grad,
        np.ones_like(x2.data)
    )
def test_stack_time_second_order_gradient():
    x1 = Tensor(np.random.randn(2, 4), requires_grad=True)
    x2 = Tensor(np.random.randn(2, 4), requires_grad=True)
    x3 = Tensor(np.random.randn(2, 4), requires_grad=True)

    output = StackTime.apply(x1, x2, x3)

    output.sum().backward(create_graph=True)

    assert isinstance(x1.grad, Tensor)
    assert isinstance(x2.grad, Tensor)
    assert isinstance(x3.grad, Tensor)

    np.testing.assert_array_equal(
        x1.grad.data,
        np.ones_like(x1.data)
    )

    np.testing.assert_array_equal(
        x2.grad.data,
        np.ones_like(x2.data)
    )

    np.testing.assert_array_equal(
        x3.grad.data,
        np.ones_like(x3.data)
    )

    # StackTime is linear, so its gradients do not depend on inputs.
    assert x1.grad.requires_grad is False
    assert x2.grad.requires_grad is False
    assert x3.grad.requires_grad is False
def test_stack_time_invalid_shapes():
    x1 = Tensor(np.random.randn(2, 4), requires_grad=True)
    x2 = Tensor(np.random.randn(3, 4), requires_grad=True)

    with pytest.raises(ValueError):
        StackTime.apply(x1, x2)
def test_stack_time_no_inputs():
    with pytest.raises(ValueError):
        StackTime.apply()
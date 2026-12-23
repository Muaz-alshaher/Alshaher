
import numpy as np
import pytest

from core.tensor import Tensor
from core.operations import MatMul, Transpose


def test_matmul_forward():
    x = Tensor(
        [[1.0, 2.0], [3.0, 4.0]],
        requires_grad=True
    )

    y = Tensor(
        [[5.0, 6.0], [7.0, 8.0]],
        requires_grad=True
    )

    output = MatMul.apply(x, y)

    expected = np.array([
        [19.0, 22.0],
        [43.0, 50.0]
    ])

    np.testing.assert_allclose(output.data, expected)


def test_matmul_backward():
    x = Tensor(
        [[1.0, 2.0], [3.0, 4.0]],
        requires_grad=True
    )

    y = Tensor(
        [[5.0, 6.0], [7.0, 8.0]],
        requires_grad=True
    )

    output = MatMul.apply(x, y)

    output.sum().backward()

    expected_x_grad = np.array([
        [11.0, 15.0],
        [11.0, 15.0]
    ])

    expected_y_grad = np.array([
        [4.0, 4.0],
        [6.0, 6.0]
    ])

    np.testing.assert_allclose(
        x.grad.data, expected_x_grad
    )

    np.testing.assert_allclose(
        y.grad.data, expected_y_grad
    )


def test_matmul_batch_broadcasting():
    x = Tensor(
        np.ones((2, 3, 4)),
        requires_grad=True
    )

    y = Tensor(
        np.ones((4, 5)),
        requires_grad=True
    )

    output = MatMul.apply(x, y)

    assert output.shape == (2, 3, 5)

    output.sum().backward()

    assert x.grad.shape == (2, 3, 4)
    assert y.grad.shape == (4, 5)

    np.testing.assert_allclose(
        x.grad.data,
        np.full((2, 3, 4), 5.0)
    )

    np.testing.assert_allclose(
        y.grad.data,
        np.full((4, 5), 6.0)
    )


def test_transpose_forward():
    x = Tensor(
        [[1.0, 2.0, 3.0],
         [4.0, 5.0, 6.0]],
        requires_grad=True
    )

    output = Transpose.apply(x)

    expected = np.array([
        [1.0, 4.0],
        [2.0, 5.0],
        [3.0, 6.0]
    ])

    np.testing.assert_allclose(output.data, expected)


def test_transpose_backward():
    x = Tensor(
        [[1.0, 2.0, 3.0],
         [4.0, 5.0, 6.0]],
        requires_grad=True
    )

    Transpose.apply(x).sum().backward()

    np.testing.assert_allclose(
        x.grad.data,
        np.ones((2, 3))
    )


def test_matmul_rejects_vectors():
    x = Tensor([1.0, 2.0])
    y = Tensor([[1.0], [2.0]])

    with pytest.raises(ValueError):
        MatMul.apply(x, y)

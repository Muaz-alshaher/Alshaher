
import numpy as np
import pytest

from core.tensor import Tensor


def test_non_scalar_backward_without_gradient():
    """Non-scalar output must require an initial gradient."""

    x = Tensor([1.0, 2.0, 3.0])
    y = x * 2.0

    with pytest.raises(
        RuntimeError,
        match="gradient must be provided"
    ):
        y.backward()


def test_non_scalar_backward_with_numpy_gradient():
    """Backward should support a NumPy initial gradient."""

    x = Tensor([1.0, 2.0, 3.0])
    y = x * 2.0

    gradient = np.array([1.0, 1.0, 1.0])

    y.backward(gradient=gradient)

    np.testing.assert_allclose(
        x.grad,
        np.array([2.0, 2.0, 2.0])
    )


def test_non_scalar_backward_with_custom_gradient():
    """Each output element should use its corresponding gradient."""

    x = Tensor([1.0, 2.0, 3.0])
    y = x * 2.0

    gradient = np.array([1.0, 2.0, 3.0])

    y.backward(gradient=gradient)

    np.testing.assert_allclose(
        x.grad,
        np.array([2.0, 4.0, 6.0])
    )


def test_non_scalar_backward_with_tensor_gradient():
    """Backward should accept a Tensor as initial gradient."""

    x = Tensor([1.0, 2.0, 3.0])
    y = x * 3.0

    gradient = Tensor([1.0, 2.0, 3.0], requires_grad=False)

    y.backward(gradient=gradient)

    np.testing.assert_allclose(
        x.grad,
        np.array([3.0, 6.0, 9.0])
    )


def test_non_scalar_backward_shape_mismatch():
    """Initial gradient shape must match output shape."""

    x = Tensor([1.0, 2.0, 3.0])
    y = x * 2.0

    gradient = np.array([1.0, 2.0])

    with pytest.raises(
        ValueError,
        match="Initial gradient shape must match output shape"
    ):
        y.backward(gradient=gradient)


def test_scalar_backward_without_gradient():
    """Scalar backward should continue working without a gradient."""

    x = Tensor(3.0)
    y = x ** 2

    y.backward()

    np.testing.assert_allclose(
        x.grad,
        np.array(6.0)
    )


def test_non_scalar_backward_accumulates_shared_gradients():
    """Gradients from multiple paths should be accumulated."""

    x = Tensor([1.0, 2.0, 3.0])

    y1 = x * 2.0
    y2 = x * 3.0

    y = y1 + y2

    gradient = np.array([1.0, 1.0, 1.0])

    y.backward(gradient=gradient)

    np.testing.assert_allclose(
        x.grad,
        np.array([5.0, 5.0, 5.0])
    )


def test_non_scalar_backward_with_matrix_gradient():
    """Initial gradient should preserve multidimensional shapes."""

    x = Tensor([
        [1.0, 2.0],
        [3.0, 4.0]
    ])

    y = x * 2.0

    gradient = np.array([
        [1.0, 2.0],
        [3.0, 4.0]
    ])

    y.backward(gradient=gradient)

    expected = np.array([
        [2.0, 4.0],
        [6.0, 8.0]
    ])

    np.testing.assert_allclose(
        x.grad,
        expected
    )


import numpy as np
import pytest

from core.tensor import Tensor
from core.nn.maxpool2d import MaxPool2d


def test_maxpool_forward():
    x = Tensor(
        [[[
            [1, 3, 2, 4],
            [5, 6, 7, 8],
            [9, 2, 1, 3],
            [4, 5, 6, 7],
        ]]],
        requires_grad=True,
    )

    pool = MaxPool2d(kernel_size=2, stride=2)
    output = pool(x)

    expected = np.array([[[[6, 8], [9, 7]]]])

    np.testing.assert_allclose(output.data, expected)


def test_maxpool_backward():
    x = Tensor(
        [[[
            [1, 3],
            [5, 6],
        ]]],
        requires_grad=True,
    )

    output = MaxPool2d(2)(x)
    output.backward()

    expected_grad = np.array(
        [[[
            [0, 0],
            [0, 1],
        ]]]
    )

    np.testing.assert_allclose(x.grad, expected_grad)


def test_maxpool_overlapping_windows():
    x = Tensor(
        [[[
            [1, 2, 3],
            [4, 9, 6],
            [7, 8, 5],
        ]]],
        requires_grad=True,
    )

    output = MaxPool2d(kernel_size=2, stride=1)(x)
    output.sum().backward()

    expected_grad = np.array(
        [[[
            [0, 0, 0],
            [0, 4, 0],
            [0, 0, 0],
        ]]]
    )

    np.testing.assert_allclose(x.grad, expected_grad)


def test_maxpool_padding():
    x = Tensor(
        [[[
            [1, 2],
            [3, 4],
        ]]],
        requires_grad=True,
    )

    output = MaxPool2d(
        kernel_size=2,
        stride=1,
        padding=1,
    )(x)

    assert output.shape == (1, 1, 3, 3)

    output.sum().backward()

    assert x.grad.shape == x.shape
    assert np.all(np.isfinite(x.grad))


def test_maxpool_multiple_channels():
    x = Tensor(
        np.array([
            [
                [[1, 2], [3, 4]],
                [[5, 6], [7, 8]],
            ]
        ]),
        requires_grad=True,
    )

    output = MaxPool2d(2)(x)

    expected = np.array([[[[4]], [[8]]]])

    np.testing.assert_allclose(output.data, expected)


def test_maxpool_invalid_input():
    x = Tensor(np.ones((2, 3, 4)), requires_grad=True)

    with pytest.raises(ValueError):
        MaxPool2d(2)(x)


def test_maxpool_invalid_kernel():
    with pytest.raises(ValueError):
        MaxPool2d(0)


def test_maxpool_invalid_stride():
    with pytest.raises(ValueError):
        MaxPool2d(2, stride=0)


def test_maxpool_invalid_padding():
    with pytest.raises(ValueError):
        MaxPool2d(2, padding=-1)

def test_maxpool_create_graph_returns_tensor():
    x = Tensor(
        [[[
            [1.0, 2.0],
            [3.0, 9.0],
        ]]],
        requires_grad=True,
    )

    output = MaxPool2d(2)(x)

    output.backward(create_graph=True)

    assert isinstance(x.grad, Tensor)
    np.testing.assert_allclose(
        x.grad.data,
        [[[
            [0.0, 0.0],
            [0.0, 1.0],
        ]]],
    )


def test_maxpool_create_graph_with_padding():
    x = Tensor(
        [[[
            [1.0, 2.0],
            [3.0, 9.0],
        ]]],
        requires_grad=True,
    )

    output = MaxPool2d(2, stride=1, padding=1)(x)

    output.sum().backward(create_graph=True)

    assert isinstance(x.grad, Tensor)
    assert x.grad.shape == x.shape
    assert np.all(np.isfinite(x.grad.data))


def test_maxpool_backward_tensor_tracks_grad_output():
    x = Tensor(
        [[[
            [1.0, 2.0],
            [3.0, 9.0],
        ]]],
        requires_grad=True,
    )

    output = MaxPool2d(2)(x)

    # A differentiable upstream gradient.
    upstream = output * 2.0

    upstream.sum().backward(create_graph=True)

    assert isinstance(x.grad, Tensor)
    np.testing.assert_allclose(
        x.grad.data,
        [[[
            [0.0, 0.0],
            [0.0, 2.0],
        ]]],
    )

def test_maxpool_create_graph_returns_tensor():
    x = Tensor(
        [[[
            [1.0, 2.0],
            [3.0, 9.0],
        ]]],
        requires_grad=True,
    )

    output = MaxPool2d(2)(x)
    output.sum().backward(create_graph=True)

    assert isinstance(x.grad, Tensor)

    np.testing.assert_allclose(
        x.grad.data,
        [[[
            [0.0, 0.0],
            [0.0, 1.0],
        ]]],
    )


def test_maxpool_create_graph_with_padding():
    x = Tensor(
        [[[
            [1.0, 2.0],
            [3.0, 9.0],
        ]]],
        requires_grad=True,
    )

    output = MaxPool2d(
        kernel_size=2,
        stride=1,
        padding=1,
    )(x)

    output.sum().backward(create_graph=True)

    assert isinstance(x.grad, Tensor)
    assert x.grad.shape == x.shape
    assert np.all(np.isfinite(x.grad.data))


def test_maxpool_create_graph_tracks_upstream_gradient():
    x = Tensor(
        [[[
            [1.0, 2.0],
            [3.0, 9.0],
        ]]],
        requires_grad=True,
    )

    output = MaxPool2d(2)(x)

    upstream = Tensor(
        [[[[2.0]]]],
        requires_grad=True,
    )

    output.backward(
        gradient=upstream,
        create_graph=True,
    )

    assert isinstance(x.grad, Tensor)
    assert x.grad.creator is not None

    x.grad.sum().backward()

    np.testing.assert_allclose(
        upstream.grad,
        [[[[1.0]]]],
    )

def test_maxpool_create_graph_tracks_upstream_gradient():
    x = Tensor(
        np.array([[[[1.0, 2.0],
                    [3.0, 9.0]]]]),
        requires_grad=True
    )

    pool = MaxPool2d(kernel_size=2)

    output = pool(x)

    upstream = Tensor(
        np.array([[[[2.0]]]]),
        requires_grad=True
    )

    output.backward(
        gradient=upstream,
        create_graph=True
    )

    # First-order gradient
    assert isinstance(x.grad, Tensor)
    assert x.grad.creator is not None
    assert x.grad.requires_grad

    expected = np.array([[[[0.0, 0.0],
                           [0.0, 2.0]]]])

    np.testing.assert_allclose(
        x.grad.data,
        expected
    )

    # Second-order gradient with respect to upstream
    x.grad.sum().backward()

    np.testing.assert_allclose(
        upstream.grad.data,
        np.array([[[[1.0]]]])
    )
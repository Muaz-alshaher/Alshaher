import numpy as np
import pytest

from core import Tensor
from core.nn import Conv2d


def test_conv2d_output_shape():
    layer = Conv2d(
        in_channels=1,
        out_channels=2,
        kernel_size=3,
    )

    x = Tensor(np.random.randn(1, 1, 5, 5))

    output = layer(x)

    assert output.shape == (1, 2, 3, 3)


def test_conv2d_with_padding():
    layer = Conv2d(
        in_channels=1,
        out_channels=1,
        kernel_size=3,
        padding=1,
    )

    x = Tensor(np.random.randn(1, 1, 5, 5))

    output = layer(x)

    assert output.shape == (1, 1, 5, 5)


def test_conv2d_with_stride():
    layer = Conv2d(
        in_channels=1,
        out_channels=1,
        kernel_size=3,
        stride=2,
    )

    x = Tensor(np.random.randn(1, 1, 7, 7))

    output = layer(x)

    assert output.shape == (1, 1, 3, 3)


def test_conv2d_without_bias():
    layer = Conv2d(
        in_channels=1,
        out_channels=2,
        kernel_size=3,
        bias=False,
    )

    x = Tensor(np.random.randn(1, 1, 5, 5))

    output = layer(x)

    assert output.shape == (1, 2, 3, 3)
    assert layer.bias is None

    params = list(layer.parameters())

    assert len(params) == 1
    assert params[0] is layer.weight


def test_conv2d_parameters():
    layer = Conv2d(
        in_channels=3,
        out_channels=8,
        kernel_size=3,
    )

    params = list(layer.parameters())

    assert len(params) == 2
    assert layer.weight in params
    assert layer.bias in params


def test_conv2d_backward():
    np.random.seed(42)

    layer = Conv2d(
        in_channels=1,
        out_channels=1,
        kernel_size=2,
        bias=True,
    )

    x = Tensor(
        np.random.randn(1, 1, 3, 3),
        requires_grad=True,
    )

    output = layer(x)
    loss = output.sum()

    loss.backward()

    assert x.grad is not None
    assert layer.weight.grad is not None
    assert layer.bias.grad is not None

    assert x.grad.shape == x.shape
    assert layer.weight.grad.shape == layer.weight.shape
    assert layer.bias.grad.shape == layer.bias.shape


def test_conv2d_rejects_wrong_input_channels():
    layer = Conv2d(
        in_channels=3,
        out_channels=4,
        kernel_size=3,
    )

    x = Tensor(np.random.randn(1, 1, 5, 5))

    with pytest.raises(ValueError):
        layer(x)


def test_conv2d_rejects_wrong_input_dimensions():
    layer = Conv2d(
        in_channels=1,
        out_channels=2,
        kernel_size=3,
    )

    x = Tensor(np.random.randn(1, 5, 5))

    with pytest.raises(ValueError):
        layer(x)
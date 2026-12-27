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


def test_conv2d_second_derivative_with_respect_to_input():
    np.random.seed(42)

    layer = Conv2d(
        in_channels=1,
        out_channels=1,
        kernel_size=2,
        bias=False,
    )

    x = Tensor(
        np.random.randn(1, 1, 3, 3),
        requires_grad=True,
    )

    output = layer(x)
    loss = output.sum()

    loss.backward(create_graph=True)

    assert isinstance(x.grad, Tensor)

    first_grad = x.grad

    # Differentiate the first gradient with respect to weights.
    first_grad.sum().backward()

    assert layer.weight.grad is not None


def test_conv2d_second_derivative_with_respect_to_weight():
    np.random.seed(42)

    layer = Conv2d(
        in_channels=1,
        out_channels=1,
        kernel_size=2,
        bias=False,
    )

    x = Tensor(
        np.random.randn(1, 1, 3, 3),
        requires_grad=True,
    )

    output = layer(x)
    loss = output.sum()

    loss.backward(create_graph=True)

    assert isinstance(layer.weight.grad, Tensor)

    first_grad = layer.weight.grad

    # Differentiate the first gradient with respect to input.
    first_grad.sum().backward()

    assert x.grad is not None



def test_conv2d_bias_gradient_with_create_graph():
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

    loss.backward(create_graph=True)

    assert layer.bias.grad is not None
    assert isinstance(layer.bias.grad, Tensor)

    # For sum reduction, each bias gradient equals
    # the number of output spatial positions.
    expected = np.array([4.0])

    np.testing.assert_allclose(
        layer.bias.grad.data,
        expected
    )

def numerical_gradient(array, evaluate, eps=1e-6):
    numerical_grad = np.zeros_like(array, dtype=np.float64)

    for index in np.ndindex(array.shape):
        original = array[index]

        array[index] = original + eps
        positive = evaluate()

        array[index] = original - eps
        negative = evaluate()

        array[index] = original

        numerical_grad[index] = (
            positive - negative
        ) / (2.0 * eps)

    return numerical_grad


def test_conv2d_numerical_gradient_check():
    np.random.seed(42)

    x_data = np.random.randn(1, 2, 4, 4)
    weight_data = np.random.randn(2, 2, 2, 2)
    bias_data = np.random.randn(2)

    # Use non-trivial stride and padding.
    layer = Conv2d(
        in_channels=2,
        out_channels=2,
        kernel_size=2,
        stride=(1, 2),
        padding=1,
    )

    layer.weight.data = weight_data.copy()
    layer.bias.data = bias_data.copy()

    x = Tensor(x_data.copy(), requires_grad=True)

    output = layer(x)
    upstream = np.random.randn(*output.shape)

    # Analytical gradients.
    output.backward(gradient=upstream)

    analytical_x = x.grad.copy()
    analytical_weight = layer.weight.grad.copy()
    analytical_bias = layer.bias.grad.copy()

    def evaluate():
        temporary_layer = Conv2d(
            in_channels=2,
            out_channels=2,
            kernel_size=2,
            stride=(1, 2),
            padding=1,
        )

        temporary_layer.weight.data = weight_data.copy()
        temporary_layer.bias.data = bias_data.copy()

        temporary_x = Tensor(
            x_data.copy(),
            requires_grad=False,
        )

        temporary_output = temporary_layer(temporary_x)

        return np.sum(temporary_output.data * upstream)

    # Numerical gradient with respect to input.
    numerical_x = numerical_gradient(
        x_data,
        lambda: evaluate(),
    )

    # Numerical gradient with respect to weights.
    numerical_weight = numerical_gradient(
        weight_data,
        lambda: evaluate(),
    )

    # Numerical gradient with respect to bias.
    numerical_bias = numerical_gradient(
        bias_data,
        lambda: evaluate(),
    )

    assert np.allclose(
        analytical_x,
        numerical_x,
        atol=1e-5,
        rtol=1e-4,
    )

    assert np.allclose(
        analytical_weight,
        numerical_weight,
        atol=1e-5,
        rtol=1e-4,
    )

    assert np.allclose(
        analytical_bias,
        numerical_bias,
        atol=1e-5,
        rtol=1e-4,
    )

def test_conv2d_second_order_gradient_check():
    np.random.seed(42)

    x_data = np.random.randn(1, 1, 3, 3)
    weight_data = np.random.randn(1, 1, 2, 2)
    bias_data = np.random.randn(1)

    probe = np.random.randn(*x_data.shape)

    def evaluate_directional_gradient(
        x_values,
        weight_values,
        bias_values,
    ):
        layer = Conv2d(
            in_channels=1,
            out_channels=1,
            kernel_size=2,
        )

        layer.weight.data = weight_values.copy()
        layer.bias.data = bias_values.copy()

        x = Tensor(
            x_values.copy(),
            requires_grad=True,
        )

        output = layer(x)
        loss = 0.5 * (output * output).sum()

        loss.backward()

        # Directional derivative of the first gradient.
        return np.sum(x.grad * probe)

    # Analytical first and second derivatives.
    layer = Conv2d(
        in_channels=1,
        out_channels=1,
        kernel_size=2,
    )

    layer.weight.data = weight_data.copy()
    layer.bias.data = bias_data.copy()

    x = Tensor(x_data.copy(), requires_grad=True)

    output = layer(x)
    loss = 0.5 * (output * output).sum()

    loss.backward(create_graph=True)

    assert isinstance(x.grad, Tensor)
    assert x.grad.requires_grad

    first_gradient = x.grad

    second_loss = (first_gradient * probe).sum()

    # Clear accumulated first-order gradients.
    x.zero_grad()
    layer.weight.zero_grad()
    layer.bias.zero_grad()

    second_loss.backward()

    analytical_x = x.grad.copy()
    analytical_weight = layer.weight.grad.copy()
    analytical_bias = layer.bias.grad.copy()

    # Numerical Hessian-vector product.
    numerical_x = numerical_gradient(
        x_data,
        lambda: evaluate_directional_gradient(
            x_data,
            weight_data,
            bias_data,
        ),
        eps=1e-5,
    )

    numerical_weight = numerical_gradient(
        weight_data,
        lambda: evaluate_directional_gradient(
            x_data,
            weight_data,
            bias_data,
        ),
        eps=1e-5,
    )

    numerical_bias = numerical_gradient(
        bias_data,
        lambda: evaluate_directional_gradient(
            x_data,
            weight_data,
            bias_data,
        ),
        eps=1e-5,
    )

    assert np.allclose(
        analytical_x,
        numerical_x,
        atol=2e-5,
        rtol=2e-4,
    )

    assert np.allclose(
        analytical_weight,
        numerical_weight,
        atol=2e-5,
        rtol=2e-4,
    )

    assert np.allclose(
        analytical_bias,
        numerical_bias,
        atol=2e-5,
        rtol=2e-4,
    )
def test_conv2d_with_dilation():
    layer = Conv2d(
        in_channels=1,
        out_channels=1,
        kernel_size=3,
        dilation=2,
    )

    x = Tensor(np.random.randn(1, 1, 7, 7))

    output = layer(x)

    assert output.shape == (1, 1, 3, 3)


def test_conv2d_with_dilation_and_padding():
    layer = Conv2d(
        in_channels=1,
        out_channels=1,
        kernel_size=3,
        padding=2,
        dilation=2,
    )

    x = Tensor(np.random.randn(1, 1, 7, 7))

    output = layer(x)

    assert output.shape == (1, 1, 7, 7)


def test_conv2d_with_tuple_dilation():
    layer = Conv2d(
        in_channels=1,
        out_channels=1,
        kernel_size=3,
        dilation=(2, 1),
    )

    x = Tensor(np.random.randn(1, 1, 7, 7))

    output = layer(x)

    assert output.shape == (1, 1, 3, 5)


def test_conv2d_dilation_backward():
    np.random.seed(42)

    layer = Conv2d(
        in_channels=1,
        out_channels=2,
        kernel_size=2,
        dilation=2,
    )

    x = Tensor(
        np.random.randn(1, 1, 5, 5),
        requires_grad=True,
    )

    output = layer(x)
    output.sum().backward()

    assert x.grad is not None
    assert layer.weight.grad is not None
    assert layer.bias.grad is not None


def test_conv2d_dilation_create_graph():
    np.random.seed(42)

    layer = Conv2d(
        in_channels=1,
        out_channels=1,
        kernel_size=2,
        dilation=2,
        bias=False,
    )

    x = Tensor(
        np.random.randn(1, 1, 5, 5),
        requires_grad=True,
    )

    output = layer(x)
    output.sum().backward(create_graph=True)

    assert isinstance(x.grad, Tensor)
    assert isinstance(layer.weight.grad, Tensor)


def test_conv2d_rejects_invalid_dilation():
    with pytest.raises(ValueError):
        Conv2d(
            in_channels=1,
            out_channels=1,
            kernel_size=3,
            dilation=0,
        )

    with pytest.raises(TypeError):
        Conv2d(
            in_channels=1,
            out_channels=1,
            kernel_size=3,
            dilation=1.5,
        )

def test_conv2d_with_groups():
    layer = Conv2d(
        in_channels=4,
        out_channels=8,
        kernel_size=3,
        groups=2,
    )

    x = Tensor(np.random.randn(2, 4, 8, 8))

    output = layer(x)

    assert output.shape == (2, 8, 6, 6)
    assert layer.weight.shape == (8, 2, 3, 3)

def test_conv2d_depthwise():
    layer = Conv2d(
        in_channels=4,
        out_channels=4,
        kernel_size=3,
        padding=1,
        groups=4,
    )

    x = Tensor(np.random.randn(2, 4, 8, 8))

    output = layer(x)

    assert output.shape == (2, 4, 8, 8)
    assert layer.weight.shape == (4, 1, 3, 3)

def test_conv2d_groups_backward():
    layer = Conv2d(
        in_channels=4,
        out_channels=8,
        kernel_size=3,
        groups=2,
    )

    x = Tensor(
        np.random.randn(2, 4, 6, 6),
        requires_grad=True,
    )

    output = layer(x)
    loss = output.sum()

    loss.backward()

    assert x.grad is not None
    assert layer.weight.grad is not None
    assert layer.bias.grad is not None

    assert x.grad.shape == x.shape
    assert layer.weight.grad.shape == (8, 2, 3, 3)

def test_conv2d_groups_with_dilation():
    layer = Conv2d(
        in_channels=4,
        out_channels=8,
        kernel_size=3,
        padding=2,
        dilation=2,
        groups=2,
    )

    x = Tensor(np.random.randn(1, 4, 9, 9))

    output = layer(x)

    assert output.shape == (1, 8, 9, 9)
def test_conv2d_groups_higher_order_gradients():
    layer = Conv2d(
        in_channels=4,
        out_channels=4,
        kernel_size=2,
        groups=2,
        bias=False,
    )

    x = Tensor(
        np.random.randn(1, 4, 4, 4),
        requires_grad=True,
    )

    output = layer(x)
    loss = output.sum()

    loss.backward(create_graph=True)

    assert isinstance(x.grad, Tensor)
    assert isinstance(layer.weight.grad, Tensor)

    first_grad = x.grad

    first_grad.sum().backward()

    assert layer.weight.grad is not None
def test_conv2d_rejects_invalid_groups():
    with pytest.raises(ValueError):
        Conv2d(4, 8, 3, groups=0)

    with pytest.raises(ValueError):
        Conv2d(4, 8, 3, groups=3)

    with pytest.raises(ValueError):
        Conv2d(4, 7, 3, groups=2)

    with pytest.raises(TypeError):
        Conv2d(4, 8, 3, groups=2.5)
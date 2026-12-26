
import numpy as np

from core import Tensor
from core.nn import Conv2d, BatchNorm2d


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


def test_conv2d_batchnorm_autograd_integration():
    np.random.seed(42)

    x_data = np.random.randn(2, 1, 4, 4)
    conv_weight = np.random.randn(2, 1, 2, 2)
    conv_bias = np.random.randn(2)

    gamma = np.array([1.2, 0.8])
    beta = np.array([0.2, -0.3])

    conv = Conv2d(
        in_channels=1,
        out_channels=2,
        kernel_size=2,
        padding=1,
    )

    bn = BatchNorm2d(
        num_features=2,
        affine=True,
    )

    conv.weight.data = conv_weight.copy()
    conv.bias.data = conv_bias.copy()

    bn.weight.data = gamma.copy()
    bn.bias.data = beta.copy()

    x = Tensor(x_data.copy(), requires_grad=True)

    # Forward through both layers.
    conv_output = conv(x)
    output = bn(conv_output)

    upstream = np.random.randn(*output.shape)

    # Backward through the complete graph.
    output.backward(gradient=upstream)

    # Verify gradient propagation to every learnable input.
    assert x.grad is not None
    assert conv.weight.grad is not None
    assert conv.bias.grad is not None
    assert bn.weight.grad is not None
    assert bn.bias.grad is not None

    assert x.grad.shape == x.shape
    assert conv.weight.grad.shape == conv.weight.shape
    assert conv.bias.grad.shape == conv.bias.shape
    assert bn.weight.grad.shape == bn.weight.shape
    assert bn.bias.grad.shape == bn.bias.shape

    analytical = {
        "x": x.grad.copy(),
        "conv_weight": conv.weight.grad.copy(),
        "conv_bias": conv.bias.grad.copy(),
        "gamma": bn.weight.grad.copy(),
        "beta": bn.bias.grad.copy(),
    }

    def evaluate():
        temporary_conv = Conv2d(
            in_channels=1,
            out_channels=2,
            kernel_size=2,
            padding=1,
        )

        temporary_bn = BatchNorm2d(
            num_features=2,
            affine=True,
        )

        temporary_conv.weight.data = conv_weight.copy()
        temporary_conv.bias.data = conv_bias.copy()

        temporary_bn.weight.data = gamma.copy()
        temporary_bn.bias.data = beta.copy()

        temporary_x = Tensor(
            x_data.copy(),
            requires_grad=False,
        )

        result = temporary_bn(temporary_conv(temporary_x))

        return np.sum(result.data * upstream)

    # Numerical gradients for the entire composed operation.
    numerical = {
        "x": numerical_gradient(x_data, evaluate),
        "conv_weight": numerical_gradient(conv_weight, evaluate),
        "conv_bias": numerical_gradient(conv_bias, evaluate),
        "gamma": numerical_gradient(gamma, evaluate),
        "beta": numerical_gradient(beta, evaluate),
    }

    for name in analytical:
        assert np.allclose(
            analytical[name],
            numerical[name],
            atol=2e-5,
            rtol=2e-4,
        ), (
            f"Gradient mismatch for {name}.\n"
            f"Analytical:\n{analytical[name]}\n"
            f"Numerical:\n{numerical[name]}"
        )

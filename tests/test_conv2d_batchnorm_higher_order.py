
import numpy as np

from core import Tensor
from core.nn import Conv2d, BatchNorm2d


def numerical_gradient(array, evaluate, eps=1e-5):
    result = np.zeros_like(array, dtype=np.float64)

    for index in np.ndindex(array.shape):
        original = array[index]

        array[index] = original + eps
        positive = evaluate()

        array[index] = original - eps
        negative = evaluate()

        array[index] = original

        result[index] = (
            positive - negative
        ) / (2.0 * eps)

    return result


def test_conv2d_batchnorm_create_graph():
    np.random.seed(42)

    x_data = np.random.randn(1, 1, 3, 3)
    conv_weight = np.random.randn(2, 1, 2, 2)
    conv_bias = np.random.randn(2)

    gamma = np.array([1.2, 0.8])
    beta = np.array([0.2, -0.3])

    probe = np.random.randn(*x_data.shape)

    def build_layers():
        conv = Conv2d(
            in_channels=1,
            out_channels=2,
            kernel_size=2,
        )

        bn = BatchNorm2d(
            num_features=2,
            affine=True,
        )

        conv.weight.data = conv_weight.copy()
        conv.bias.data = conv_bias.copy()

        bn.weight.data = gamma.copy()
        bn.bias.data = beta.copy()

        return conv, bn

    def evaluate_directional_gradient(
        x_values,
        weight_values,
        bias_values,
        gamma_values,
        beta_values,
    ):
        conv, bn = build_layers()

        conv.weight.data = weight_values.copy()
        conv.bias.data = bias_values.copy()

        bn.weight.data = gamma_values.copy()
        bn.bias.data = beta_values.copy()

        x = Tensor(
            x_values.copy(),
            requires_grad=True,
        )

        output = bn(conv(x))

        loss = 0.5 * (output * output).sum()

        loss.backward()

        return np.sum(x.grad * probe)

    # ----------------------------------
    # Analytical first-order gradients
    # ----------------------------------

    conv, bn = build_layers()

    x = Tensor(
        x_data.copy(),
        requires_grad=True,
    )

    output = bn(conv(x))

    loss = 0.5 * (output * output).sum()

    loss.backward(create_graph=True)

    # Every learnable path should preserve its graph.
    assert isinstance(x.grad, Tensor)
    assert isinstance(conv.weight.grad, Tensor)
    assert isinstance(conv.bias.grad, Tensor)
    assert isinstance(bn.weight.grad, Tensor)
    assert isinstance(bn.bias.grad, Tensor)

    assert x.grad.requires_grad
    assert conv.weight.grad.requires_grad
    assert conv.bias.grad.requires_grad
    assert bn.weight.grad.requires_grad
    assert bn.bias.grad.requires_grad

    # ----------------------------------
    # Analytical second-order gradients
    # ----------------------------------

    first_gradient_x = x.grad

    second_loss = (first_gradient_x * probe).sum()

    x.zero_grad()
    conv.weight.zero_grad()
    conv.bias.zero_grad()
    bn.weight.zero_grad()
    bn.bias.zero_grad()

    second_loss.backward()

    analytical = {
        "x": x.grad.copy(),
        "conv_weight": conv.weight.grad.copy(),
        "conv_bias": conv.bias.grad.copy(),
        "gamma": bn.weight.grad.copy(),
        "beta": bn.bias.grad.copy(),
    }

    # ----------------------------------
    # Numerical second-order gradients
    # ----------------------------------

    numerical = {
        "x": numerical_gradient(
            x_data,
            lambda: evaluate_directional_gradient(
                x_data,
                conv_weight,
                conv_bias,
                gamma,
                beta,
            ),
        ),

        "conv_weight": numerical_gradient(
            conv_weight,
            lambda: evaluate_directional_gradient(
                x_data,
                conv_weight,
                conv_bias,
                gamma,
                beta,
            ),
        ),

        "conv_bias": numerical_gradient(
            conv_bias,
            lambda: evaluate_directional_gradient(
                x_data,
                conv_weight,
                conv_bias,
                gamma,
                beta,
            ),
        ),

        "gamma": numerical_gradient(
            gamma,
            lambda: evaluate_directional_gradient(
                x_data,
                conv_weight,
                conv_bias,
                gamma,
                beta,
            ),
        ),

        "beta": numerical_gradient(
            beta,
            lambda: evaluate_directional_gradient(
                x_data,
                conv_weight,
                conv_bias,
                gamma,
                beta,
            ),
        ),
    }

    # ----------------------------------
    # Compare analytical and numerical
    # ----------------------------------

    for name in analytical:
        assert np.allclose(
            analytical[name],
            numerical[name],
            atol=5e-4,
            rtol=5e-4,
        ), (
            f"Second-order gradient mismatch: {name}\n"
            f"Analytical:\n{analytical[name]}\n"
            f"Numerical:\n{numerical[name]}"
        )

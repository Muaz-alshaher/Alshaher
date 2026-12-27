import numpy as np
import pytest

from core import Tensor
from core.nn import BatchNorm2d


def test_batchnorm_output_shape():
    layer = BatchNorm2d(num_features=3)

    x = Tensor(np.random.randn(4, 3, 5, 5))

    output = layer(x)

    assert output.shape == (4, 3, 5, 5)


def test_batchnorm_normalizes_each_channel():
    np.random.seed(42)

    layer = BatchNorm2d(
        num_features=2,
        momentum=0.1,
    )

    x_data = np.random.randn(4, 2, 3, 3)

    x = Tensor(x_data)
    output = layer(x)

    # Each channel should have approximately zero mean.
    channel_means = np.mean(
        output.data,
        axis=(0, 2, 3),
    )

    # Each channel should have approximately unit variance.
    channel_vars = np.var(
        output.data,
        axis=(0, 2, 3),
    )

    assert np.allclose(channel_means, 0.0, atol=1e-6)
    assert np.allclose(channel_vars, 1.0, atol=1e-4)


def test_batchnorm_initial_parameters():
    layer = BatchNorm2d(num_features=3)

    assert np.allclose(layer.weight.data, np.ones(3))
    assert np.allclose(layer.bias.data, np.zeros(3))

    params = list(layer.parameters())

    assert len(params) == 2
    assert layer.weight in params
    assert layer.bias in params


def test_batchnorm_without_affine():
    layer = BatchNorm2d(
        num_features=3,
        affine=False,
    )

    assert layer.weight is None
    assert layer.bias is None
    assert len(list(layer.parameters())) == 0

    x = Tensor(np.random.randn(4, 3, 5, 5))

    output = layer(x)

    assert output.shape == x.shape


def test_batchnorm_updates_running_statistics():
    layer = BatchNorm2d(
        num_features=2,
        momentum=0.1,
    )

    x_data = np.random.randn(4, 2, 3, 3) + 5.0

    x = Tensor(x_data)

    layer(x)

    expected_mean = np.mean(
        x_data,
        axis=(0, 2, 3),
    )

    assert np.allclose(
        layer.running_mean,
        0.1 * expected_mean,
    )

    assert layer.num_batches_tracked == 1


def test_batchnorm_eval_uses_running_statistics():
    layer = BatchNorm2d(num_features=2)

    layer.running_mean = np.array([2.0, 3.0])
    layer.running_var = np.array([4.0, 9.0])

    layer.eval()

    x = Tensor(
        np.array([
            [
                [[4.0, 4.0], [4.0, 4.0]],
                [[6.0, 6.0], [6.0, 6.0]],
            ]
        ])
    )

    output = layer(x)

    expected = np.array([
        [
            [[(4.0 - 2.0) / np.sqrt(4.0 + layer.eps)] * 2] * 2,
            [[(6.0 - 3.0) / np.sqrt(9.0 + layer.eps)] * 2] * 2,
        ]
    ])

    assert np.allclose(output.data, expected)


def test_batchnorm_eval_does_not_update_running_statistics():
    layer = BatchNorm2d(num_features=2)

    layer.running_mean = np.array([1.0, 2.0])
    layer.running_var = np.array([3.0, 4.0])

    old_mean = layer.running_mean.copy()
    old_var = layer.running_var.copy()

    layer.eval()

    x = Tensor(np.random.randn(4, 2, 3, 3))

    layer(x)

    assert np.array_equal(layer.running_mean, old_mean)
    assert np.array_equal(layer.running_var, old_var)

    assert layer.num_batches_tracked == 0


def test_batchnorm_backward():
    np.random.seed(42)

    layer = BatchNorm2d(num_features=2)

    x = Tensor(
        np.random.randn(4, 2, 3, 3),
        requires_grad=True,
    )

    output = layer(x)
    loss = output.sum()

    loss.backward()

    assert x.grad is not None
    assert layer.weight.grad is not None
    assert layer.bias.grad is not None

    assert x.grad.shape == x.shape
    assert layer.weight.grad.shape == (2,)
    assert layer.bias.grad.shape == (2,)


def test_batchnorm_train_eval_switch():
    layer = BatchNorm2d(num_features=3)

    assert layer.training is True

    layer.eval()
    assert layer.training is False

    layer.train()
    assert layer.training is True


def test_batchnorm_rejects_wrong_channels():
    layer = BatchNorm2d(num_features=3)

    x = Tensor(np.random.randn(4, 2, 5, 5))

    with pytest.raises(ValueError):
        layer(x)


def test_batchnorm_rejects_wrong_dimensions():
    layer = BatchNorm2d(num_features=3)

    x = Tensor(np.random.randn(4, 3, 5))

    with pytest.raises(ValueError):
        layer(x)

def test_batchnorm_create_graph():
    np.random.seed(42)

    layer = BatchNorm2d(num_features=2)

    x = Tensor(
        np.random.randn(2, 2, 3, 3),
        requires_grad=True,
    )

    output = layer(x)

    upstream = Tensor(
        np.random.randn(*output.shape),
        requires_grad=False,
    )

    loss = (output * upstream).sum()

    loss.backward(create_graph=True)

    assert isinstance(x.grad, Tensor)
    assert isinstance(layer.weight.grad, Tensor)
    assert isinstance(layer.bias.grad, Tensor)

    assert x.grad.requires_grad
    assert layer.weight.grad.requires_grad

    # beta gradient depends only on the fixed upstream gradient.
    assert not layer.bias.grad.requires_grad

def test_batchnorm_second_derivative_with_respect_to_input():
    np.random.seed(42)

    layer = BatchNorm2d(num_features=2)

    x = Tensor(
        np.random.randn(2, 2, 3, 3),
        requires_grad=True,
    )

    output = layer(x)

    upstream = Tensor(
        np.random.randn(*output.shape),
        requires_grad=False,
    )

    loss = (output * upstream).sum()

    loss.backward(create_graph=True)

    first_grad = x.grad

    assert isinstance(first_grad, Tensor)
    assert first_grad.requires_grad

    probe = Tensor(
        np.random.randn(*x.shape),
        requires_grad=False,
    )

    second_loss = (first_grad * probe).sum()

    second_loss.backward()

    assert x.grad is not None
    assert layer.weight.grad is not None


def test_batchnorm_second_derivative_with_respect_to_weight():
    np.random.seed(42)

    layer = BatchNorm2d(num_features=2)

    x = Tensor(
        np.random.randn(2, 2, 3, 3),
        requires_grad=True,
    )

    output = layer(x)

    upstream = Tensor(
        np.random.randn(*output.shape),
        requires_grad=False,
    )

    loss = (output * upstream).sum()

    loss.backward(create_graph=True)

    first_grad = layer.weight.grad

    assert isinstance(first_grad, Tensor)
    assert first_grad.requires_grad

    probe = Tensor(
        np.random.randn(*layer.weight.shape),
        requires_grad=False,
    )

    second_loss = (first_grad * probe).sum()

    second_loss.backward()

    assert x.grad is not None
    assert layer.weight.grad is not None

def test_batchnorm_first_order_gradient_check():
    np.random.seed(123)

    eps = 1e-5
    tolerance = 1e-5

    x_data = np.random.randn(2, 2, 2, 2)
    gamma = np.array([1.2, 0.8])
    beta = np.array([0.3, -0.2])

    upstream = np.random.randn(*x_data.shape)

    def evaluate(x, w, b):
        layer = BatchNorm2d(num_features=2)
        layer.weight.data = w.copy()
        layer.bias.data = b.copy()

        output = layer(Tensor(x, requires_grad=False))

        return np.sum(output.data * upstream)

    # Analytical gradients
    layer = BatchNorm2d(num_features=2)
    layer.weight.data = gamma.copy()
    layer.bias.data = beta.copy()

    x = Tensor(x_data.copy(), requires_grad=True)

    output = layer(x)
    loss = (output * Tensor(upstream, requires_grad=False)).sum()
    loss.backward()

    analytical_x = x.grad.copy()
    analytical_gamma = layer.weight.grad.copy()
    analytical_beta = layer.bias.grad.copy()

    def numerical_gradient(data, objective):
        numerical = np.zeros_like(data)

        for index in np.ndindex(data.shape):
            positive = data.copy()
            negative = data.copy()

            positive[index] += eps
            negative[index] -= eps

            numerical[index] = (
                objective(positive) - objective(negative)
            ) / (2 * eps)

        return numerical

    numerical_x = numerical_gradient(
        x_data,
        lambda value: evaluate(value, gamma, beta),
    )

    numerical_gamma = numerical_gradient(
        gamma,
        lambda value: evaluate(x_data, value, beta),
    )

    numerical_beta = numerical_gradient(
        beta,
        lambda value: evaluate(x_data, gamma, value),
    )

    np.testing.assert_allclose(
        analytical_x, numerical_x,
        atol=tolerance, rtol=tolerance,
    )

    np.testing.assert_allclose(
        analytical_gamma, numerical_gamma,
        atol=tolerance, rtol=tolerance,
    )

    np.testing.assert_allclose(
        analytical_beta, numerical_beta,
        atol=tolerance, rtol=tolerance,
    )
def test_batchnorm_second_order_gradient_check():
    np.random.seed(123)

    eps = 1e-5
    tolerance = 2e-4

    x_data = np.random.randn(2, 2, 2, 2)
    gamma = np.array([1.2, 0.8])
    beta = np.array([0.3, -0.2])

    upstream = np.random.randn(*x_data.shape)
    probe = np.random.randn(*x_data.shape)

    def first_gradient(x_data):
        layer = BatchNorm2d(num_features=2)
        layer.weight.data = gamma.copy()
        layer.bias.data = beta.copy()

        x = Tensor(x_data.copy(), requires_grad=True)

        output = layer(x)
        loss = (
            output * Tensor(upstream, requires_grad=False)
        ).sum()

        loss.backward()

        return x.grad.copy()

    # Numerical Hessian-vector product.
    numerical_hvp = np.zeros_like(x_data)

    for index in np.ndindex(x_data.shape):
        positive = x_data.copy()
        negative = x_data.copy()

        positive[index] += eps
        negative[index] -= eps

        positive_value = np.sum(
            first_gradient(positive) * probe
        )

        negative_value = np.sum(
            first_gradient(negative) * probe
        )

        numerical_hvp[index] = (
            positive_value - negative_value
        ) / (2 * eps)

    # Analytical Hessian-vector product.
    layer = BatchNorm2d(num_features=2)
    layer.weight.data = gamma.copy()
    layer.bias.data = beta.copy()

    x = Tensor(x_data.copy(), requires_grad=True)

    output = layer(x)

    loss = (
        output * Tensor(upstream, requires_grad=False)
    ).sum()

    loss.backward(create_graph=True)

    first_grad = x.grad

    second_loss = (
        first_grad * Tensor(probe, requires_grad=False)
    ).sum()

    # Remove the first-order accumulated gradient.
    x.grad = None

    second_loss.backward()

    analytical_hvp = x.grad

    np.testing.assert_allclose(
        analytical_hvp,
        numerical_hvp,
        atol=tolerance,
        rtol=tolerance,
    )

def test_batchnorm_eval_backward():
    np.random.seed(42)

    layer = BatchNorm2d(num_features=2)
    layer.running_mean = np.array([1.0, -2.0])
    layer.running_var = np.array([4.0, 9.0])
    layer.weight.data = np.array([2.0, 0.5])
    layer.bias.data = np.array([0.3, -0.2])

    layer.eval()

    x = Tensor(
        np.random.randn(2, 2, 3, 3),
        requires_grad=True,
    )

    output = layer(x)
    upstream = np.random.randn(*output.shape)

    output.backward(gradient=upstream)

    expected_x_grad = (
        upstream
        * layer.weight.data.reshape(1, 2, 1, 1)
        / np.sqrt(layer.running_var.reshape(1, 2, 1, 1) + layer.eps)
    )

    expected_weight_grad = np.sum(
        upstream
        * (
            x.data - layer.running_mean.reshape(1, 2, 1, 1)
        )
        / np.sqrt(layer.running_var.reshape(1, 2, 1, 1) + layer.eps),
        axis=(0, 2, 3),
    )

    expected_bias_grad = np.sum(
        upstream,
        axis=(0, 2, 3),
    )

    assert np.allclose(x.grad, expected_x_grad)
    assert np.allclose(layer.weight.grad, expected_weight_grad)
    assert np.allclose(layer.bias.grad, expected_bias_grad)


def test_batchnorm_affine_false_backward():
    np.random.seed(42)

    layer = BatchNorm2d(
        num_features=2,
        affine=False,
    )

    x = Tensor(
        np.random.randn(2, 2, 3, 3),
        requires_grad=True,
    )

    output = layer(x)
    upstream = np.random.randn(*output.shape)

    output.backward(gradient=upstream)

    # In training mode, the input gradient should be calculated
    # using the BatchNorm training formula.
    assert x.grad is not None
    assert x.grad.shape == x.shape

    # affine=False means there are no learnable gamma/beta parameters.
    assert layer.weight is None
    assert layer.bias is None
    assert len(list(layer.parameters())) == 0


def test_batchnorm_eval_affine_false():
    layer = BatchNorm2d(
        num_features=2,
        affine=False,
    )

    layer.running_mean = np.array([1.0, 2.0])
    layer.running_var = np.array([4.0, 9.0])
    layer.eval()

    x = Tensor(
        np.random.randn(2, 2, 3, 3),
        requires_grad=True,
    )

    output = layer(x)
    upstream = np.random.randn(*output.shape)

    output.backward(gradient=upstream)

    expected_grad = (
        upstream
        / np.sqrt(
            layer.running_var.reshape(1, 2, 1, 1) + layer.eps
        )
    )

    assert np.allclose(x.grad, expected_grad)
    assert layer.weight is None
    assert layer.bias is None
def test_batchnorm_registers_running_statistics_as_buffers():
    layer = BatchNorm2d(num_features=3)

    assert "running_mean" in layer._buffers
    assert "running_var" in layer._buffers
    assert "num_batches_tracked" in layer._buffers

    assert len(list(layer.buffers())) == 3


def test_batchnorm_buffers_are_not_parameters():
    layer = BatchNorm2d(num_features=3)

    params = list(layer.parameters())
    buffers = dict(layer.named_buffers())

    assert len(params) == 2
    assert len(buffers) == 3

    assert "running_mean" in buffers
    assert "running_var" in buffers
    assert "num_batches_tracked" in buffers


def test_batchnorm_buffer_names():
    layer = BatchNorm2d(num_features=2)

    buffers = dict(layer.named_buffers())

    assert set(buffers.keys()) == {
        "running_mean",
        "running_var",
        "num_batches_tracked",
    }


def test_batchnorm_buffer_registration_survives_forward():
    layer = BatchNorm2d(num_features=2)

    x = Tensor(np.random.randn(4, 2, 3, 3))

    layer(x)

    assert "running_mean" in layer._buffers
    assert "running_var" in layer._buffers
    assert "num_batches_tracked" in layer._buffers

    assert layer.num_batches_tracked == 1

def test_batchnorm_state_dict_round_trip():
    layer = BatchNorm2d(num_features=3)

    x = Tensor(np.random.randn(4, 3, 5, 5))
    layer(x)

    state = layer.state_dict()

    assert "weight" in state
    assert "bias" in state
    assert "running_mean" in state
    assert "running_var" in state
    assert "num_batches_tracked" in state

    new_layer = BatchNorm2d(num_features=3)

    new_layer.load_state_dict(state)

    np.testing.assert_array_equal(
        new_layer.weight.data,
        layer.weight.data
    )

    np.testing.assert_array_equal(
        new_layer.bias.data,
        layer.bias.data
    )

    np.testing.assert_array_equal(
        new_layer.running_mean,
        layer.running_mean
    )

    np.testing.assert_array_equal(
        new_layer.running_var,
        layer.running_var
    )

    assert (
        new_layer.num_batches_tracked
        == layer.num_batches_tracked
    )
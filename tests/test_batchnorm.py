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
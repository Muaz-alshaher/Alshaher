
import numpy as np
import pytest

from core.tensor import Tensor
from core.operations import MSELoss, CrossEntropyLoss


# -------------------------
# MSELoss Tests
# -------------------------

def test_mse_forward():
    prediction = Tensor([1.0, 2.0, 3.0])
    target = Tensor([1.0, 3.0, 2.0])

    loss = MSELoss()(prediction, target)

    expected = (0.0 + 1.0 + 1.0) / 3.0

    np.testing.assert_allclose(loss.data, expected)


def test_mse_backward():
    prediction = Tensor([1.0, 2.0, 3.0])
    target = Tensor([1.0, 3.0, 2.0])

    loss = MSELoss()(prediction, target)

    loss.backward()

    expected = np.array([
        0.0,
        -2.0 / 3.0,
        2.0 / 3.0
    ])

    np.testing.assert_allclose(
        prediction.grad.data,
        expected
    )


def test_mse_sum_reduction():
    prediction = Tensor([1.0, 2.0, 3.0])
    target = Tensor([1.0, 3.0, 2.0])

    loss = MSELoss(reduction="sum")(prediction, target)

    np.testing.assert_allclose(loss.data, 2.0)


def test_mse_none_reduction():
    prediction = Tensor([1.0, 2.0, 3.0])
    target = Tensor([1.0, 3.0, 2.0])

    loss = MSELoss(reduction="none")(prediction, target)

    expected = np.array([0.0, 1.0, 1.0])

    np.testing.assert_allclose(loss.data, expected)


def test_mse_shape_mismatch():
    prediction = Tensor([1.0, 2.0])
    target = Tensor([1.0, 2.0, 3.0])

    with pytest.raises(ValueError):
        MSELoss()(prediction, target)


def test_mse_invalid_reduction():
    with pytest.raises(ValueError):
        MSELoss(reduction="invalid")


def test_mse_second_derivative():
    prediction = Tensor(3.0)
    target = Tensor(1.0)

    loss = MSELoss()(prediction, target)

    loss.backward(create_graph=True)

    first_derivative = prediction.grad

    prediction.zero_grad()

    first_derivative.backward()

    np.testing.assert_allclose(
        prediction.grad.data,
        2.0
    )


# -------------------------
# CrossEntropyLoss Tests
# -------------------------

def test_cross_entropy_forward():
    logits = Tensor([
        [2.0, 1.0, 0.1],
        [0.5, 2.5, 0.3]
    ])

    target = Tensor([0.0, 1.0])

    loss = CrossEntropyLoss()(logits, target)

    shifted = logits.data - np.max(
        logits.data,
        axis=1,
        keepdims=True
    )

    exp_logits = np.exp(shifted)

    probabilities = exp_logits / np.sum(
        exp_logits,
        axis=1,
        keepdims=True
    )

    expected = -np.mean(
        np.log(probabilities[[0, 1], [0, 1]])
    )

    np.testing.assert_allclose(loss.data, expected)


def test_cross_entropy_backward():
    logits = Tensor([
        [2.0, 1.0, 0.1],
        [0.5, 2.5, 0.3]
    ])

    target = Tensor([0.0, 1.0])

    loss = CrossEntropyLoss()(logits, target)

    loss.backward()

    shifted = logits.data - np.max(
        logits.data,
        axis=1,
        keepdims=True
    )

    exp_logits = np.exp(shifted)

    probabilities = exp_logits / np.sum(
        exp_logits,
        axis=1,
        keepdims=True
    )

    one_hot = np.array([
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0]
    ])

    expected = (probabilities - one_hot) / 2.0

    np.testing.assert_allclose(
        logits.grad.data,
        expected
    )


def test_cross_entropy_one_hot_target():
    logits = Tensor([
        [2.0, 1.0, 0.1],
        [0.5, 2.5, 0.3]
    ])

    target = Tensor([
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0]
    ])

    loss = CrossEntropyLoss()(logits, target)

    assert loss.shape == ()


def test_cross_entropy_sum_reduction():
    logits = Tensor([
        [2.0, 1.0, 0.1],
        [0.5, 2.5, 0.3]
    ])

    target = Tensor([0.0, 1.0])

    loss_mean = CrossEntropyLoss()(logits, target)
    loss_sum = CrossEntropyLoss(reduction="sum")(logits, target)

    np.testing.assert_allclose(
        loss_sum.data,
        loss_mean.data * 2.0
    )


def test_cross_entropy_none_reduction():
    logits = Tensor([
        [2.0, 1.0, 0.1],
        [0.5, 2.5, 0.3]
    ])

    target = Tensor([0.0, 1.0])

    loss = CrossEntropyLoss(reduction="none")(logits, target)

    assert loss.shape == (2,)
    assert np.all(loss.data >= 0)


def test_cross_entropy_invalid_target_index():
    logits = Tensor([[1.0, 2.0, 3.0]])
    target = Tensor([5.0])

    with pytest.raises(ValueError):
        CrossEntropyLoss()(logits, target)


def test_cross_entropy_invalid_target_shape():
    logits = Tensor([
        [1.0, 2.0, 3.0],
        [2.0, 1.0, 0.0]
    ])

    target = Tensor([1.0, 2.0, 0.0, 1.0])

    with pytest.raises(ValueError):
        CrossEntropyLoss()(logits, target)


def test_cross_entropy_numerical_stability():
    logits = Tensor([
        [1000.0, 1001.0, 1002.0],
        [-1000.0, -1001.0, -1002.0]
    ])

    target = Tensor([2.0, 0.0])

    loss = CrossEntropyLoss()(logits, target)

    assert np.isfinite(loss.data)


def test_cross_entropy_second_derivative():
    logits = Tensor([[0.5, 1.0, 1.5]])
    target = Tensor([2.0])

    loss = CrossEntropyLoss()(logits, target)

    loss.backward(create_graph=True)

    first_derivative = logits.grad

    logits.zero_grad()

    first_derivative.sum().backward()

    assert logits.grad is not None
    assert np.all(np.isfinite(logits.grad.data))

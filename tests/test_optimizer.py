
import pytest
import numpy as np

from core import Tensor,Parameter
from core.optimizer import Optimizer , SGD


def test_optimizer_initialization():

    w1 = Parameter([1.0, 2.0])
    w2 = Parameter([3.0, 4.0])

    optimizer = Optimizer([w1, w2])

    assert len(optimizer.params) == 2
    assert optimizer.params[0] is w1
    assert optimizer.params[1] is w2


def test_optimizer_accepts_generator():

    w1 = Parameter([1.0])
    w2 = Parameter([2.0])

    optimizer = Optimizer(
        parameter for parameter in [w1, w2]
    )

    assert len(optimizer.params) == 2


def test_optimizer_rejects_empty_parameters():

    with pytest.raises(ValueError):
        Optimizer([])


def test_optimizer_rejects_invalid_parameter():

    with pytest.raises(TypeError):
        Optimizer([Parameter([1.0]), [2.0]])


def test_optimizer_rejects_tensor_instead_of_iterable():

    parameter = Parameter([1.0, 2.0])

    with pytest.raises(TypeError):
        Optimizer(parameter)


def test_zero_grad():

    w1 = Parameter([1.0, 2.0])
    w2 = Parameter([3.0, 4.0])

    w1.grad = np.array([0.5, 0.6])
    w2.grad = np.array([0.7, 0.8])

    optimizer = Optimizer([w1, w2])

    optimizer.zero_grad()

    assert w1.grad is None
    assert w2.grad is None


def test_step_is_not_implemented():

    optimizer = Optimizer([
        Parameter([1.0])
    ])

    with pytest.raises(NotImplementedError):
        optimizer.step()




def test_sgd_basic_update():

    w = Parameter([2.0, 4.0])
    w.grad = np.array([0.5, 1.0])

    optimizer = SGD([w], lr=0.1)

    optimizer.step()

    np.testing.assert_allclose(
        w.data,
        [1.95, 3.90]
    )


def test_sgd_scalar_update():

    w = Parameter(2.0)
    w.grad = np.array(0.5)

    optimizer = SGD([w], lr=0.1)

    optimizer.step()

    assert np.isclose(w.data, 1.95)


def test_sgd_multiple_parameters():

    w1 = Parameter([2.0, 4.0])
    w2 = Parameter([3.0, 5.0])

    w1.grad = np.array([1.0, 2.0])
    w2.grad = np.array([0.5, 1.0])

    optimizer = SGD([w1, w2], lr=0.1)

    optimizer.step()

    np.testing.assert_allclose(
        w1.data,
        [1.9, 3.8]
    )

    np.testing.assert_allclose(
        w2.data,
        [2.95, 4.9]
    )


def test_sgd_skips_parameters_without_grad():

    w1 = Parameter([2.0])
    w2 = Parameter([4.0])

    w1.grad = np.array([1.0])

    optimizer = SGD([w1, w2], lr=0.1)

    optimizer.step()

    np.testing.assert_allclose(w1.data, [1.9])
    np.testing.assert_allclose(w2.data, [4.0])


def test_sgd_does_not_replace_parameter_data():

    w = Parameter([2.0, 4.0])
    w.grad = np.array([1.0, 1.0])

    original_data = w.data
    original_parameter = w

    optimizer = SGD([w], lr=0.1)

    optimizer.step()

    assert w is original_parameter
    assert w.data is original_data


def test_sgd_accepts_tensor_gradient():

    w = Parameter([2.0, 4.0])

    w.grad = Tensor(
        [1.0, 2.0],
        requires_grad=False
    )

    optimizer = SGD([w], lr=0.1)

    optimizer.step()

    np.testing.assert_allclose(
        w.data,
        [1.9, 3.8]
    )


def test_sgd_rejects_invalid_learning_rate():

    with pytest.raises(ValueError):
        SGD([Parameter([1.0])], lr=0)

    with pytest.raises(ValueError):
        SGD([Parameter([1.0])], lr=-0.1)

    with pytest.raises(ValueError):
        SGD([Parameter([1.0])], lr=float("inf"))

    with pytest.raises(TypeError):
        SGD([Parameter([1.0])], lr=True)


def test_sgd_rejects_gradient_shape_mismatch():

    w = Parameter([1.0, 2.0])
    w.grad = np.array([1.0])

    optimizer = SGD([w], lr=0.1)

    with pytest.raises(ValueError):
        optimizer.step()

def test_sgd_with_momentum_first_step():
    w = Parameter([10.0])

    w.grad = np.array([2.0])

    optimizer = SGD(
        [w],
        lr=0.1,
        momentum=0.9
    )

    optimizer.step()

    np.testing.assert_allclose(w.data, [9.8])
    np.testing.assert_allclose(
        optimizer.velocity[id(w)],
        [2.0]
    )


def test_sgd_with_momentum_accumulates_velocity():
    w = Parameter([10.0])

    optimizer = SGD(
        [w],
        lr=0.1,
        momentum=0.9
    )

    w.grad = np.array([2.0])
    optimizer.step()

    w.grad = np.array([2.0])
    optimizer.step()

    # v1 = 2
    # v2 = 0.9 * 2 + 2 = 3.8
    np.testing.assert_allclose(
        optimizer.velocity[id(w)],
        [3.8]
    )

    np.testing.assert_allclose(w.data, [9.42])


def test_sgd_with_momentum_multiple_steps():
    w = Parameter([10.0])

    optimizer = SGD(
        [w],
        lr=0.1,
        momentum=0.9
    )

    for _ in range(3):
        w.grad = np.array([2.0])
        optimizer.step()

    np.testing.assert_allclose(w.data, [8.878])


def test_sgd_with_zero_momentum_matches_sgd():
    w1 = Parameter([10.0])
    w2 = Parameter([10.0])

    w1.grad = np.array([2.0])
    w2.grad = np.array([2.0])

    optimizer_without_momentum = SGD(
        [w1],
        lr=0.1
    )

    optimizer_with_zero_momentum = SGD(
        [w2],
        lr=0.1,
        momentum=0.0
    )

    optimizer_without_momentum.step()
    optimizer_with_zero_momentum.step()

    np.testing.assert_allclose(w1.data, w2.data)


def test_sgd_momentum_persists_after_zero_grad():
    w = Parameter([10.0])

    optimizer = SGD(
        [w],
        lr=0.1,
        momentum=0.9
    )

    w.grad = np.array([2.0])
    optimizer.step()

    optimizer.zero_grad()

    assert w.grad is None

    # Velocity must not be reset by zero_grad().
    np.testing.assert_allclose(
        optimizer.velocity[id(w)],
        [2.0]
    )

    w.grad = np.array([2.0])
    optimizer.step()

    np.testing.assert_allclose(w.data, [9.42])


def test_sgd_momentum_skips_missing_gradient():
    w = Parameter([10.0])

    optimizer = SGD(
        [w],
        lr=0.1,
        momentum=0.9
    )

    optimizer.step()

    np.testing.assert_allclose(w.data, [10.0])
    assert id(w) not in optimizer.velocity


def test_sgd_rejects_invalid_momentum():
    with pytest.raises(ValueError):
        SGD([Parameter([1.0])], momentum=-0.1)

    with pytest.raises(ValueError):
        SGD([Parameter([1.0])], momentum=1.0)

    with pytest.raises(ValueError):
        SGD([Parameter([1.0])], momentum=float("inf"))

    with pytest.raises(TypeError):
        SGD([Parameter([1.0])], momentum=True)

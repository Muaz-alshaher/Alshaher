import numpy as np

from core.tensor import Tensor
from core.parameter import Parameter


def test_parameter_inherits_from_tensor():
    param = Parameter([1.0, 2.0])

    assert isinstance(param, Tensor)


def test_parameter_requires_grad_by_default():
    param = Parameter([1.0, 2.0])

    assert param.requires_grad is True


def test_parameter_initial_values():
    param = Parameter([1.0, 2.0, 3.0])

    np.testing.assert_array_equal(
        param.data,
        np.array([1.0, 2.0, 3.0])
    )


def test_parameter_initial_grad_is_none():
    param = Parameter([1.0, 2.0])

    assert param.grad is None


def test_parameter_is_leaf():
    param = Parameter([1.0, 2.0])

    assert param.creator is None


def test_parameter_can_disable_grad():
    param = Parameter([1.0, 2.0], requires_grad=False)

    assert param.requires_grad is False
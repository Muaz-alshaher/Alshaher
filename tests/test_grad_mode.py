
import pytest
import numpy as np

from core import Tensor, no_grad, is_grad_enabled


def test_grad_enabled_by_default():
    assert is_grad_enabled() is True


def test_no_grad_disables_gradient_tracking():
    x = Tensor([2.0, 3.0], requires_grad=True)

    with no_grad():
        y = x * x

        assert is_grad_enabled() is False
        assert y.requires_grad is False
        assert y.creator is None


def test_grad_tracking_restored_after_context():
    x = Tensor([2.0, 3.0], requires_grad=True)

    with no_grad():
        y = x * x

    assert is_grad_enabled() is True

    z = x * x

    assert z.requires_grad is True
    assert z.creator is not None


def test_no_grad_does_not_change_input_requires_grad():
    x = Tensor([2.0], requires_grad=True)

    with no_grad():
        y = x * 2

    assert x.requires_grad is True
    assert y.requires_grad is False


def test_nested_no_grad_contexts():
    assert is_grad_enabled() is True

    with no_grad():
        assert is_grad_enabled() is False

        with no_grad():
            assert is_grad_enabled() is False

        assert is_grad_enabled() is False

    assert is_grad_enabled() is True


def test_grad_tracking_restored_after_exception():
    x = Tensor([2.0], requires_grad=True)

    with pytest.raises(ValueError):
        with no_grad():
            y = x * x
            assert y.requires_grad is False
            raise ValueError("Test exception")

    assert is_grad_enabled() is True

    z = x * x
    assert z.requires_grad is True


def test_backward_not_available_for_no_grad_output():
    x = Tensor(2.0, requires_grad=True)

    with no_grad():
        y = x * x

    with pytest.raises(RuntimeError):
        y.backward()


def test_no_grad_can_be_used_multiple_times():
    x = Tensor([2.0], requires_grad=True)

    for _ in range(3):
        with no_grad():
            y = x * x
            assert y.requires_grad is False

        z = x * x
        assert z.requires_grad is True

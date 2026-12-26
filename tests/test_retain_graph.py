
import numpy as np
import pytest

from core.tensor import Tensor


def test_retain_graph_reuses_computation_graph():
    x = Tensor(2.0)
    y = x ** 2

    y.backward(retain_graph=True)
    assert np.isclose(x.grad, 4.0)

    # Reuse the same graph.
    y.backward(retain_graph=True)
    assert np.isclose(x.grad, 8.0)


def test_release_graph_prevents_reuse():
    x = Tensor(2.0)
    y = x ** 2

    y.backward(retain_graph=False)
    assert np.isclose(x.grad, 4.0)

    with pytest.raises(RuntimeError, match="graph has been freed"):
        y.backward()


def test_retain_then_release_graph():
    x = Tensor(3.0)
    y = x ** 2

    y.backward(retain_graph=True)
    assert np.isclose(x.grad, 6.0)

    # Second backward accumulates gradients and releases the graph.
    y.backward(retain_graph=False)
    assert np.isclose(x.grad, 12.0)

    with pytest.raises(RuntimeError):
        y.backward()


def test_create_graph_keeps_original_graph():
    x = Tensor(2.0)
    y = x ** 3

    y.backward(create_graph=True)

    assert isinstance(x.grad, Tensor)
    assert np.isclose(x.grad.data, 12.0)

    # create_graph=True must retain the original graph.
    y.backward(retain_graph=True)
    assert np.isclose(x.grad.data, 24.0)


def test_backward_after_zero_grad():
    x = Tensor(2.0)
    y = x ** 2

    y.backward(retain_graph=True)
    assert np.isclose(x.grad, 4.0)

    x.zero_grad()
    assert x.grad is None

    y.backward(retain_graph=True)
    assert np.isclose(x.grad, 4.0)

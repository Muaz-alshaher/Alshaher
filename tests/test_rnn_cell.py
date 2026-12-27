
import numpy as np
import pytest

from core.tensor import Tensor
from core.nn import RNNCell


def test_rnn_cell_forward_batched():

    cell = RNNCell(3, 5)

    x = Tensor(np.random.randn(4, 3))

    output = cell(x)

    assert output.shape == (4, 5)


def test_rnn_cell_forward_unbatched():

    cell = RNNCell(3, 5)

    x = Tensor(np.random.randn(3))

    output = cell(x)

    assert output.shape == (5,)


def test_rnn_cell_with_hidden_state():

    cell = RNNCell(3, 5)

    x = Tensor(np.random.randn(4, 3))
    hidden = Tensor(np.random.randn(4, 5))

    output = cell(x, hidden)

    assert output.shape == (4, 5)


def test_rnn_cell_without_bias():

    cell = RNNCell(3, 5, bias=False)

    assert cell.bias_ih is None
    assert cell.bias_hh is None

    assert len(list(cell.parameters())) == 2


def test_rnn_cell_relu():

    cell = RNNCell(
        3,
        5,
        nonlinearity="relu",
    )

    x = Tensor(np.random.randn(4, 3))

    output = cell(x)

    assert output.shape == (4, 5)
    assert np.all(output.data >= 0)


def test_rnn_cell_invalid_nonlinearity():

    with pytest.raises(ValueError):
        RNNCell(3, 5, nonlinearity="sigmoid")


def test_rnn_cell_invalid_input_size():

    with pytest.raises(ValueError):
        RNNCell(0, 5)


def test_rnn_cell_invalid_input_shape():

    cell = RNNCell(3, 5)

    x = Tensor(np.random.randn(4, 6))

    with pytest.raises(ValueError):
        cell(x)


def test_rnn_cell_invalid_hidden_shape():

    cell = RNNCell(3, 5)

    x = Tensor(np.random.randn(4, 3))
    hidden = Tensor(np.random.randn(4, 6))

    with pytest.raises(ValueError):
        cell(x, hidden)


def test_rnn_cell_gradient_flow():

    cell = RNNCell(3, 5)

    x = Tensor(np.random.randn(4, 3))
    hidden = Tensor(np.zeros((4, 5)), requires_grad=False)

    output = cell(x, hidden)

    loss = output.sum()

    loss.backward()

    assert cell.weight_ih.grad is not None
    assert cell.weight_hh.grad is not None

    assert cell.bias_ih.grad is not None
    assert cell.bias_hh.grad is not None

    assert x.grad is not None


def test_rnn_cell_gradient_accumulation_across_timesteps():

    cell = RNNCell(3, 5)

    x1 = Tensor(np.random.randn(2, 3))
    x2 = Tensor(np.random.randn(2, 3))

    h0 = Tensor(
        np.zeros((2, 5)),
        requires_grad=False,
    )

    h1 = cell(x1, h0)
    h2 = cell(x2, h1)

    loss = h2.sum()

    loss.backward()

    assert x1.grad is not None
    assert x2.grad is not None

    assert cell.weight_ih.grad is not None
    assert cell.weight_hh.grad is not None

    assert np.any(cell.weight_ih.grad != 0)
    assert np.any(cell.weight_hh.grad != 0)

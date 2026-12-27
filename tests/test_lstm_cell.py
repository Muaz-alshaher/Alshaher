import numpy as np
import pytest

from core.tensor import Tensor
from core.nn.lstm_cell import LSTMCell


def test_lstm_cell_unbatched_output_shapes():
    layer = LSTMCell(3, 5)

    x = Tensor(
        np.random.randn(3),
        requires_grad=True,
    )

    hidden, cell = layer(x)

    assert hidden.shape == (5,)
    assert cell.shape == (5,)


def test_lstm_cell_batched_output_shapes():
    layer = LSTMCell(3, 5)

    x = Tensor(
        np.random.randn(4, 3),
        requires_grad=True,
    )

    hidden, cell = layer(x)

    assert hidden.shape == (4, 5)
    assert cell.shape == (4, 5)


def test_lstm_cell_with_initial_states():
    layer = LSTMCell(3, 5)

    x = Tensor(
        np.random.randn(2, 3),
        requires_grad=True,
    )

    h0 = Tensor(
        np.random.randn(2, 5),
        requires_grad=True,
    )

    c0 = Tensor(
        np.random.randn(2, 5),
        requires_grad=True,
    )

    hidden, cell = layer(x, (h0, c0))

    assert hidden.shape == (2, 5)
    assert cell.shape == (2, 5)


def test_lstm_cell_without_bias():
    layer = LSTMCell(3, 5, bias=False)

    assert layer.bias_i is None
    assert layer.bias_f is None
    assert layer.bias_g is None
    assert layer.bias_o is None

    x = Tensor(
        np.random.randn(2, 3),
        requires_grad=True,
    )

    hidden, cell = layer(x)

    assert hidden.shape == (2, 5)
    assert cell.shape == (2, 5)


def test_lstm_cell_gradient_flow():
    layer = LSTMCell(3, 5)

    x = Tensor(
        np.random.randn(2, 3),
        requires_grad=True,
    )

    hidden, cell = layer(x)

    loss = hidden.sum() + cell.sum()

    loss.backward()

    assert x.grad is not None

    for parameter in layer.parameters():
        assert parameter.grad is not None


def test_lstm_cell_gradient_flow_to_initial_states():
    layer = LSTMCell(3, 5)

    x = Tensor(
        np.random.randn(2, 3),
        requires_grad=True,
    )

    h0 = Tensor(
        np.random.randn(2, 5),
        requires_grad=True,
    )

    c0 = Tensor(
        np.random.randn(2, 5),
        requires_grad=True,
    )

    hidden, cell = layer(x, (h0, c0))

    loss = hidden.sum() + cell.sum()
    loss.backward()

    assert h0.grad is not None
    assert c0.grad is not None


def test_lstm_cell_gradient_accumulation_across_timesteps():
    layer = LSTMCell(3, 5)

    x1 = Tensor(
        np.random.randn(2, 3),
        requires_grad=True,
    )

    x2 = Tensor(
        np.random.randn(2, 3),
        requires_grad=True,
    )

    h1, c1 = layer(x1)
    h2, c2 = layer(x2, (h1, c1))

    loss = h2.sum() + c2.sum()

    loss.backward()

    assert x1.grad is not None
    assert x2.grad is not None

    for parameter in layer.parameters():
        assert parameter.grad is not None


def test_lstm_cell_invalid_input():
    layer = LSTMCell(3, 5)

    with pytest.raises(TypeError):
        layer(np.random.randn(2, 3))

    with pytest.raises(ValueError):
        layer(Tensor(np.random.randn(2, 4)))


def test_lstm_cell_invalid_hidden_state():
    layer = LSTMCell(3, 5)

    x = Tensor(np.random.randn(2, 3))

    with pytest.raises(TypeError):
        layer(x, Tensor(np.random.randn(2, 5)))

    with pytest.raises(ValueError):
        layer(
            x,
            (
                Tensor(np.random.randn(2, 4)),
                Tensor(np.random.randn(2, 5)),
            ),
        )


def test_lstm_cell_invalid_initial_state_type():
    layer = LSTMCell(3, 5)

    x = Tensor(np.random.randn(2, 3))

    with pytest.raises(TypeError):
        layer(x, (np.zeros((2, 5)), Tensor(np.zeros((2, 5)))))


def test_lstm_cell_invalid_dimensions():
    layer = LSTMCell(3, 5)

    with pytest.raises(ValueError):
        layer(Tensor(np.random.randn(2, 3, 4)))


def test_lstm_cell_invalid_constructor_arguments():
    with pytest.raises(ValueError):
        LSTMCell(0, 5)

    with pytest.raises(ValueError):
        LSTMCell(3, 0)

    with pytest.raises(TypeError):
        LSTMCell(3.5, 5)

    with pytest.raises(TypeError):
        LSTMCell(3, 5, bias=1)
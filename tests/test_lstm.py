
import numpy as np
import pytest

from core.tensor import Tensor
from core.nn.lstm import LSTM


def test_lstm_output_shapes():
    layer = LSTM(3, 5)

    x = Tensor(np.random.randn(4, 6, 3))

    output, (hidden, cell) = layer(x)

    assert output.shape == (4, 6, 5)
    assert hidden.shape == (4, 5)
    assert cell.shape == (4, 5)


def test_lstm_unbatched():
    layer = LSTM(3, 5)

    x = Tensor(np.random.randn(6, 3))

    output, (hidden, cell) = layer(x)

    assert output.shape == (6, 5)
    assert hidden.shape == (5,)
    assert cell.shape == (5,)


def test_lstm_initial_states():
    layer = LSTM(3, 5)

    x = Tensor(np.random.randn(4, 6, 3))

    hx = (
        Tensor(np.random.randn(4, 5)),
        Tensor(np.random.randn(4, 5)),
    )

    output, (hidden, cell) = layer(x, hx)

    assert output.shape == (4, 6, 5)
    assert hidden.shape == (4, 5)
    assert cell.shape == (4, 5)


def test_lstm_gradient_flow():
    layer = LSTM(3, 5)

    x = Tensor(np.random.randn(4, 6, 3))

    output, (hidden, cell) = layer(x)

    output.sum().backward()

    assert x.grad is not None

    for parameter in layer.parameters():
        assert parameter.grad is not None


def test_lstm_initial_state_gradients():
    layer = LSTM(3, 5)

    x = Tensor(np.random.randn(4, 6, 3))

    hx = (
        Tensor(np.random.randn(4, 5)),
        Tensor(np.random.randn(4, 5)),
    )

    output, _ = layer(x, hx)

    output.sum().backward()

    assert hx[0].grad is not None
    assert hx[1].grad is not None


def test_lstm_invalid_input():
    layer = LSTM(3, 5)

    with pytest.raises(ValueError):
        layer(Tensor(np.random.randn(4, 3, 2, 1)))


def test_lstm_invalid_hidden_shape():
    layer = LSTM(3, 5)

    x = Tensor(np.random.randn(4, 6, 3))

    hx = (
        Tensor(np.random.randn(4, 4)),
        Tensor(np.random.randn(4, 5)),
    )

    with pytest.raises(ValueError):
        layer(x, hx)

def test_lstm_bptt():
    batch_size = 2
    sequence_length = 3
    input_size = 4
    hidden_size = 5

    lstm = LSTM(input_size, hidden_size)

    x = Tensor(
        np.random.randn(batch_size, sequence_length, input_size),
        requires_grad=True
    )

    output, (hidden, cell) = lstm(x)

    assert output.shape == (batch_size, sequence_length, hidden_size)
    assert hidden.shape == (batch_size, hidden_size)
    assert cell.shape == (batch_size, hidden_size)

    output.sum().backward()

    assert x.grad is not None

    for parameter in lstm.parameters():
        assert parameter.grad is not None
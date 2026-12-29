
import numpy as np
import pytest

from core.tensor import Tensor
from core.nn.rnn import RNN


def test_rnn_output_shapes():
    layer = RNN(3, 5)

    x = Tensor(np.random.randn(4, 6, 3))

    output, hidden = layer(x)

    assert output.shape == (4, 6, 5)
    assert hidden.shape == (4, 5)


def test_rnn_unbatched():
    layer = RNN(3, 5)

    x = Tensor(np.random.randn(6, 3))

    output, hidden = layer(x)

    assert output.shape == (6, 5)
    assert hidden.shape == (5,)


def test_rnn_initial_hidden():
    layer = RNN(3, 5)

    x = Tensor(np.random.randn(4, 6, 3))
    hx = Tensor(np.random.randn(4, 5))

    output, hidden = layer(x, hx)

    assert output.shape == (4, 6, 5)
    assert hidden.shape == (4, 5)


def test_rnn_gradient_flow():
    layer = RNN(3, 5)

    x = Tensor(np.random.randn(4, 6, 3))

    output, hidden = layer(x)

    output.sum().backward()

    assert x.grad is not None

    for parameter in layer.parameters():
        assert parameter.grad is not None


def test_rnn_initial_hidden_gradient():
    layer = RNN(3, 5)

    x = Tensor(np.random.randn(4, 6, 3))
    hx = Tensor(np.random.randn(4, 5))

    output, _ = layer(x, hx)

    output.sum().backward()

    assert hx.grad is not None


def test_rnn_invalid_input():
    layer = RNN(3, 5)

    with pytest.raises(ValueError):
        layer(Tensor(np.random.randn(4, 3, 2, 1)))


def test_rnn_invalid_hidden_shape():
    layer = RNN(3, 5)

    x = Tensor(np.random.randn(4, 6, 3))
    hx = Tensor(np.random.randn(4, 4))

    with pytest.raises(ValueError):
        layer(x, hx)


def test_rnn_bptt():
    batch_size = 2
    sequence_length = 3
    input_size = 4
    hidden_size = 5

    rnn = RNN(input_size, hidden_size)

    x = Tensor(
        np.random.randn(batch_size, sequence_length, input_size),
        requires_grad=True
    )

    output, hidden = rnn(x)

    assert output.shape == (batch_size, sequence_length, hidden_size)
    assert hidden.shape == (batch_size, hidden_size)

    output.sum().backward()

    assert x.grad is not None

    for parameter in rnn.parameters():
        assert parameter.grad is not None
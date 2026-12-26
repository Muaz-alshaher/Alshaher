import numpy as np
import pytest

from core import Tensor, Parameter, Module
from core.nn import Sequential
from core.module_list import ModuleList

class Scale(Module):
    def __init__(self, value):
        super().__init__()
        self.weight = Parameter(value)

    def forward(self, x):
        return x * self.weight


class Add(Module):
    def __init__(self, value):
        super().__init__()
        self.value = value

    def forward(self, x):
        return x + self.value


def test_sequential_initialization():
    model = Sequential(
        Scale(2.0),
        Scale(3.0)
    )

    assert len(model) == 2
    assert isinstance(model.layers, ModuleList)


def test_sequential_with_iterable():
    model = Sequential([
        Scale(2.0),
        Scale(3.0)
    ])

    assert len(model) == 2


def test_sequential_forward():
    model = Sequential(
        Scale(2.0),
        Add(1.0),
        Scale(3.0)
    )

    x = Tensor([1.0, 2.0], requires_grad=False)

    output = model(x)

    np.testing.assert_allclose(
        output.data,
        np.array([9.0, 15.0])
    )


def test_sequential_empty():
    model = Sequential()

    x = Tensor([1.0, 2.0])
    output = model(x)

    assert output is x


def test_sequential_parameters():
    model = Sequential(
        Scale(2.0),
        Scale(3.0)
    )

    params = list(model.parameters())

    assert len(params) == 2
    assert model[0].weight in params
    assert model[1].weight in params


def test_sequential_named_parameters():
    model = Sequential(
        Scale(2.0),
        Scale(3.0)
    )

    names = dict(model.named_parameters())

    assert "layers.0.weight" in names
    assert "layers.1.weight" in names


def test_sequential_backward():
    model = Sequential(
        Scale(2.0),
        Scale(3.0)
    )

    x = Tensor([1.0, 2.0])

    output = model(x)
    loss = output.sum()

    loss.backward()

    assert x.grad is not None
    assert model[0].weight.grad is not None
    assert model[1].weight.grad is not None


def test_sequential_train_mode():
    model = Sequential(
        Scale(2.0),
        Sequential(
            Scale(3.0),
            Scale(4.0)
        )
    )

    model.train()

    assert model.training is True
    assert model[0].training is True
    assert model[1].training is True
    assert model[1][0].training is True
    assert model[1][1].training is True


def test_sequential_eval_mode():
    model = Sequential(
        Scale(2.0),
        Scale(3.0)
    )

    model.eval()

    assert model.training is False
    assert model[0].training is False
    assert model[1].training is False


def test_sequential_append():
    model = Sequential(Scale(2.0))

    result = model.append(Scale(3.0))

    assert result is model
    assert len(model) == 2


def test_sequential_extend():
    model = Sequential(Scale(2.0))

    model.extend([
        Scale(3.0),
        Scale(4.0)
    ])

    assert len(model) == 3


def test_sequential_insert():
    model = Sequential(
        Scale(2.0),
        Scale(4.0)
    )

    model.insert(1, Scale(3.0))

    assert len(model) == 3
    assert model[1].weight.data == 3.0


def test_sequential_pop():
    model = Sequential(
        Scale(2.0),
        Scale(3.0)
    )

    removed = model.pop()

    assert isinstance(removed, Scale)
    assert len(model) == 1


def test_sequential_indexing():
    first = Scale(2.0)
    second = Scale(3.0)

    model = Sequential(first, second)

    assert model[0] is first
    assert model[1] is second


def test_sequential_slicing():
    model = Sequential(
        Scale(2.0),
        Scale(3.0),
        Scale(4.0)
    )

    sliced = model[1:]

    assert isinstance(sliced, Sequential)
    assert len(sliced) == 2
    assert sliced[0] is model[1]


def test_sequential_iteration():
    first = Scale(2.0)
    second = Scale(3.0)

    model = Sequential(first, second)

    assert list(model) == [first, second]


def test_sequential_rejects_invalid_module():
    with pytest.raises(TypeError):
        Sequential(
            Scale(2.0),
            "invalid"
        )


def test_sequential_append_rejects_invalid_module():
    model = Sequential()

    with pytest.raises(TypeError):
        model.append("invalid")


import pytest

from core import Module, Parameter, ModuleList, Tensor


class SimpleLayer(Module):

    def __init__(self, size=2):
        super().__init__()

        self.weight = Parameter([1.0] * size)
        self.bias = Parameter([0.5] * size)

    def forward(self, x):
        return x * self.weight + self.bias


def test_module_list_initialization():

    layers = ModuleList([
        SimpleLayer(),
        SimpleLayer(),
    ])

    assert len(layers) == 2
    assert isinstance(layers[0], SimpleLayer)
    assert isinstance(layers[1], SimpleLayer)


def test_module_registration():

    layers = ModuleList([
        SimpleLayer(),
        SimpleLayer(),
    ])

    assert "0" in layers._params
    assert "1" in layers._params


def test_parameters_registration():

    layers = ModuleList([
        SimpleLayer(),
        SimpleLayer(),
    ])

    params = list(layers.parameters())

    assert len(params) == 4


def test_append():

    layers = ModuleList()

    layers.append(SimpleLayer())
    layers.append(SimpleLayer())

    assert len(layers) == 2
    assert len(list(layers.parameters())) == 4


def test_extend():

    layers = ModuleList()

    layers.extend([
        SimpleLayer(),
        SimpleLayer(),
    ])

    assert len(layers) == 2
    assert len(list(layers.parameters())) == 4


def test_insert():

    layers = ModuleList([
        SimpleLayer(),
        SimpleLayer(),
    ])

    new_layer = SimpleLayer()

    layers.insert(1, new_layer)

    assert len(layers) == 3
    assert layers[1] is new_layer
    assert len(list(layers.parameters())) == 6


def test_pop():

    layers = ModuleList([
        SimpleLayer(),
        SimpleLayer(),
    ])

    removed = layers.pop()

    assert isinstance(removed, SimpleLayer)
    assert len(layers) == 1
    assert len(list(layers.parameters())) == 2


def test_remove():

    first = SimpleLayer()
    second = SimpleLayer()

    layers = ModuleList([first, second])

    layers.remove(first)

    assert len(layers) == 1
    assert layers[0] is second


def test_clear():

    layers = ModuleList([
        SimpleLayer(),
        SimpleLayer(),
    ])

    layers.clear()

    assert len(layers) == 0
    assert len(list(layers.parameters())) == 0
    assert len(layers._params) == 0


def test_indexing():

    layers = ModuleList([
        SimpleLayer(),
        SimpleLayer(),
    ])

    assert isinstance(layers[0], SimpleLayer)


def test_slicing():

    layers = ModuleList([
        SimpleLayer(),
        SimpleLayer(),
        SimpleLayer(),
    ])

    result = layers[:2]

    assert isinstance(result, ModuleList)
    assert len(result) == 2
    assert len(list(result.parameters())) == 4


def test_setitem():

    layers = ModuleList([
        SimpleLayer(),
        SimpleLayer(),
    ])

    new_layer = SimpleLayer()

    layers[0] = new_layer

    assert layers[0] is new_layer
    assert len(list(layers.parameters())) == 4


def test_slice_assignment():

    layers = ModuleList([
        SimpleLayer(),
        SimpleLayer(),
        SimpleLayer(),
    ])

    layers[0:2] = [SimpleLayer()]

    assert len(layers) == 2
    assert len(list(layers.parameters())) == 4


def test_deletion():

    layers = ModuleList([
        SimpleLayer(),
        SimpleLayer(),
    ])

    del layers[0]

    assert len(layers) == 1
    assert len(list(layers.parameters())) == 2
    assert layers[0] is not None


def test_iteration():

    layers = ModuleList([
        SimpleLayer(),
        SimpleLayer(),
    ])

    items = list(layers)

    assert len(items) == 2


def test_invalid_module():

    with pytest.raises(TypeError):
        ModuleList([Tensor([1.0])])


def test_train_mode():

    layers = ModuleList([
        SimpleLayer(),
        SimpleLayer(),
    ])

    layers.eval()

    assert layers.training is False

    for layer in layers:
        assert layer.training is False


def test_train_mode_propagation():

    layers = ModuleList([
        SimpleLayer(),
        SimpleLayer(),
    ])

    layers.eval()
    layers.train()

    assert layers.training is True

    for layer in layers:
        assert layer.training is True


def test_module_replacement_registration():

    layers = ModuleList([
        SimpleLayer(),
        SimpleLayer(),
    ])

    layers[0] = SimpleLayer()

    assert set(layers._params) == {"0", "1"}
    assert len(list(layers.parameters())) == 4

import pytest
import numpy as np

from core import Tensor, Parameter, Module


class SimpleModule(Module):

    def __init__(self):
        super().__init__()

        self.weight = Parameter([1.0, 2.0])
        self.bias = Parameter([0.5, 0.5])

    def forward(self, x):
        return x * self.weight + self.bias


class NestedModule(Module):

    def __init__(self):
        super().__init__()

        self.layer1 = SimpleModule()
        self.layer2 = SimpleModule()

    def forward(self, x):
        x = self.layer1(x)
        return self.layer2(x)


def test_module_initialization():
    model = Module()

    assert model.training is True
    assert model._params == set()


def test_parameter_registration():
    model = SimpleModule()

    assert "weight" in model._params
    assert "bias" in model._params


def test_parameters_returns_registered_parameters():
    model = SimpleModule()

    params = list(model.parameters())

    assert len(params) == 2
    assert all(isinstance(p, Parameter) for p in params)


def test_nested_parameters():
    model = NestedModule()

    params = list(model.parameters())

    assert len(params) == 4


def test_parameter_replacement():
    model = SimpleModule()

    model.weight = Tensor([1.0, 2.0])

    assert "weight" not in model._params
    assert len(list(model.parameters())) == 1


def test_parameter_deletion():
    model = SimpleModule()

    del model.weight

    assert "weight" not in model._params
    assert len(list(model.parameters())) == 1


def test_train_mode():
    model = NestedModule()

    model.train()

    assert model.training is True
    assert model.layer1.training is True
    assert model.layer2.training is True


def test_eval_mode():
    model = NestedModule()

    model.eval()

    assert model.training is False
    assert model.layer1.training is False
    assert model.layer2.training is False


def test_train_mode_propagation():
    model = NestedModule()

    model.eval()
    model.train()

    assert model.training is True
    assert model.layer1.training is True
    assert model.layer2.training is True


def test_train_rejects_non_boolean():
    model = SimpleModule()

    with pytest.raises(ValueError):
        model.train("yes")


def test_module_call():
    model = SimpleModule()

    x = Tensor([2.0, 3.0], requires_grad=False)

    output = model(x)

    expected = np.array([2.5, 6.5])

    np.testing.assert_allclose(output.data, expected)


def test_forward_must_be_implemented():
    model = Module()

    with pytest.raises(NotImplementedError):
        model(Tensor([1.0]))


def test_named_parameters():
    model = NestedModule()

    params = dict(model.named_parameters())

    assert "layer1.weight" in params
    assert "layer1.bias" in params
    assert "layer2.weight" in params
    assert "layer2.bias" in params

    assert len(params) == 4


def test_shared_parameter_not_duplicated():
    model = SimpleModule()

    model.shared_weight = model.weight

    params = list(model.parameters())

    assert len(params) == 2


def test_module_replacement():
    model = NestedModule()

    model.layer1 = Tensor([1.0])

    params = list(model.parameters())

    assert len(params) == 2


def test_module_deletion():
    model = NestedModule()

    del model.layer1

    params = list(model.parameters())

    assert len(params) == 2


def test_circular_module_reference():
    model = NestedModule()

    model.layer1.child = model

    params = list(model.parameters())

    assert len(params) == 4

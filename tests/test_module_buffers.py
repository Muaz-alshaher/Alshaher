import numpy as np
import pytest

from core import Module, Parameter


class SimpleModule(Module):

    def __init__(self):
        super().__init__()

        self.weight = Parameter([1.0, 2.0])

        self.register_buffer(
            "running_mean",
            np.zeros(2)
        )

        self.register_buffer(
            "running_var",
            np.ones(2)
        )


class NestedModule(Module):

    def __init__(self):
        super().__init__()

        self.layer1 = SimpleModule()
        self.layer2 = SimpleModule()


def test_buffer_registration():
    model = SimpleModule()

    assert "running_mean" in model._buffers
    assert "running_var" in model._buffers


def test_buffers_are_not_parameters():
    model = SimpleModule()

    assert len(list(model.parameters())) == 1
    assert len(list(model.buffers())) == 2


def test_named_buffers():
    model = SimpleModule()

    buffers = dict(model.named_buffers())

    assert "running_mean" in buffers
    assert "running_var" in buffers


def test_nested_buffers():
    model = NestedModule()

    buffers = dict(model.named_buffers())

    assert "layer1.running_mean" in buffers
    assert "layer1.running_var" in buffers
    assert "layer2.running_mean" in buffers
    assert "layer2.running_var" in buffers

    assert len(buffers) == 4


def test_buffer_update_preserves_registration():
    model = SimpleModule()

    model.running_mean = np.array([2.0, 3.0])

    assert "running_mean" in model._buffers

    np.testing.assert_array_equal(
        model.running_mean,
        [2.0, 3.0]
    )


def test_buffer_deletion():
    model = SimpleModule()

    del model.running_mean

    assert "running_mean" not in model._buffers


def test_buffer_rejects_parameter_assignment():
    model = SimpleModule()

    with pytest.raises(TypeError):
        model.running_mean = Parameter([1.0, 2.0])


def test_buffer_rejects_duplicate_registration():
    model = SimpleModule()

    with pytest.raises(KeyError):
        model.register_buffer("running_mean", np.zeros(2))


def test_buffer_rejects_invalid_name():
    model = SimpleModule()

    with pytest.raises(ValueError):
        model.register_buffer("layer.running_mean", np.zeros(2))


def test_buffer_persistent_flag():
    model = Module()

    model.register_buffer(
        "temporary",
        np.zeros(2),
        persistent=False
    )

    assert model._buffers["temporary"] is False
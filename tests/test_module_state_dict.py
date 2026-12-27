import numpy as np
import pytest

from core import Module, Parameter


class SimpleModule(Module):

    def __init__(self):
        super().__init__()

        self.weight = Parameter([1.0, 2.0])
        self.bias = Parameter([0.5])

        self.register_buffer(
            "running_mean",
            np.array([0.1, 0.2])
        )

        self.register_buffer(
            "temporary",
            np.array([10.0]),
            persistent=False
        )


class NestedModule(Module):

    def __init__(self):
        super().__init__()

        self.layer1 = SimpleModule()
        self.layer2 = SimpleModule()


def test_state_dict_contains_parameters():
    model = SimpleModule()

    state = model.state_dict()

    assert "weight" in state
    assert "bias" in state

    np.testing.assert_array_equal(
        state["weight"],
        [1.0, 2.0]
    )


def test_state_dict_contains_only_persistent_buffers():
    model = SimpleModule()

    state = model.state_dict()

    assert "running_mean" in state
    assert "temporary" not in state


def test_state_dict_contains_nested_parameters_and_buffers():
    model = NestedModule()

    state = model.state_dict()

    assert "layer1.weight" in state
    assert "layer1.bias" in state
    assert "layer1.running_mean" in state

    assert "layer2.weight" in state
    assert "layer2.bias" in state
    assert "layer2.running_mean" in state

    assert "layer1.temporary" not in state
    assert "layer2.temporary" not in state


def test_state_dict_returns_copies():
    model = SimpleModule()

    state = model.state_dict()

    state["weight"][0] = 100.0
    state["running_mean"][0] = 100.0

    assert model.weight.data[0] == 1.0
    assert model.running_mean[0] == 0.1


def test_load_state_dict_restores_parameters():
    model = SimpleModule()

    state = model.state_dict()

    state["weight"] = np.array([5.0, 6.0])
    state["bias"] = np.array([3.0])

    model.load_state_dict(state)

    np.testing.assert_array_equal(
        model.weight.data,
        [5.0, 6.0]
    )

    np.testing.assert_array_equal(
        model.bias.data,
        [3.0]
    )


def test_load_state_dict_restores_buffers():
    model = SimpleModule()

    state = model.state_dict()

    state["running_mean"] = np.array([4.0, 5.0])

    model.load_state_dict(state)

    np.testing.assert_array_equal(
        model.running_mean,
        [4.0, 5.0]
    )


def test_load_state_dict_restores_nested_modules():
    model = NestedModule()

    state = model.state_dict()

    state["layer1.weight"] = np.array([3.0, 4.0])
    state["layer2.weight"] = np.array([7.0, 8.0])

    model.load_state_dict(state)

    np.testing.assert_array_equal(
        model.layer1.weight.data,
        [3.0, 4.0]
    )

    np.testing.assert_array_equal(
        model.layer2.weight.data,
        [7.0, 8.0]
    )


def test_load_state_dict_preserves_parameter_objects():
    model = SimpleModule()

    original_weight = model.weight
    original_bias = model.bias

    state = model.state_dict()

    state["weight"] = np.array([5.0, 6.0])
    state["bias"] = np.array([7.0])

    model.load_state_dict(state)

    assert model.weight is original_weight
    assert model.bias is original_bias


def test_load_state_dict_preserves_buffer_registration():
    model = SimpleModule()

    state = model.state_dict()
    state["running_mean"] = np.array([3.0, 4.0])

    model.load_state_dict(state)

    assert "running_mean" in model._buffers
    assert model._buffers["running_mean"] is True


def test_load_state_dict_rejects_missing_keys():
    model = SimpleModule()

    state = model.state_dict()
    del state["weight"]

    with pytest.raises(RuntimeError, match="Missing keys"):
        model.load_state_dict(state)


def test_load_state_dict_rejects_unexpected_keys():
    model = SimpleModule()

    state = model.state_dict()
    state["unknown"] = np.array([1.0])

    with pytest.raises(RuntimeError, match="Unexpected keys"):
        model.load_state_dict(state)


def test_load_state_dict_strict_false():
    model = SimpleModule()

    state = {
        "weight": np.array([5.0, 6.0]),
        "unknown": np.array([100.0]),
    }

    model.load_state_dict(state, strict=False)

    np.testing.assert_array_equal(
        model.weight.data,
        [5.0, 6.0]
    )


def test_load_state_dict_rejects_parameter_shape_mismatch():
    model = SimpleModule()

    state = model.state_dict()
    state["weight"] = np.array([1.0, 2.0, 3.0])

    with pytest.raises(RuntimeError, match="Shape mismatch"):
        model.load_state_dict(state)


def test_load_state_dict_rejects_buffer_shape_mismatch():
    model = SimpleModule()

    state = model.state_dict()
    state["running_mean"] = np.array([1.0, 2.0, 3.0])

    with pytest.raises(RuntimeError, match="Shape mismatch"):
        model.load_state_dict(state)


def test_load_state_dict_does_not_partially_update_on_error():
    model = SimpleModule()

    original_weight = model.weight.data.copy()
    original_mean = model.running_mean.copy()

    state = model.state_dict()

    state["weight"] = np.array([5.0, 6.0])
    state["running_mean"] = np.array([1.0, 2.0, 3.0])

    with pytest.raises(RuntimeError, match="Shape mismatch"):
        model.load_state_dict(state)

    np.testing.assert_array_equal(
        model.weight.data,
        original_weight
    )

    np.testing.assert_array_equal(
        model.running_mean,
        original_mean
    )


def test_load_state_dict_updates_equal_scalar_buffers_correctly():
    model = Module()

    model.left = Module()
    model.right = Module()

    model.left.register_buffer("counter", 0)
    model.right.register_buffer("counter", 0)

    state = model.state_dict()

    state["left.counter"] = 10
    state["right.counter"] = 20

    model.load_state_dict(state)

    assert model.left.counter == 10
    assert model.right.counter == 20


def test_load_state_dict_returns_module():
    model = SimpleModule()

    state = model.state_dict()

    result = model.load_state_dict(state)

    assert result is model


def test_load_state_dict_rejects_invalid_input():
    model = SimpleModule()

    with pytest.raises(TypeError):
        model.load_state_dict([1, 2, 3])

    with pytest.raises(TypeError):
        model.load_state_dict(
            model.state_dict(),
            strict="yes"
        )
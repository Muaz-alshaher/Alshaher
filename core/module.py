
from core.parameter import Parameter

import numpy as np
import copy

from collections.abc import Mapping
from core.parameter import Parameter
from core.tensor import Tensor
class Module:

    def __init__(self):
        # Stores names of registered Parameters and child Modules.
        object.__setattr__(self, "_params", set())
        object.__setattr__(self, "_buffers", {})
        # Default mode is training.
        self.training = True

    def __setattr__(self, name, value):
        """
        Automatically register Parameters and child Modules.

        If an existing Parameter or Module is replaced with
        an ordinary Python object, its registration is removed.
        """

        # Assign the attribute first.
        object.__setattr__(self, name, value)

        registered = self.__dict__.get("_params")

        buffers = self.__dict__.get("_buffers")

        if buffers is not None and name in buffers:
            if isinstance(value, (Parameter, Module)):
                raise TypeError(
                    f"Cannot assign a Parameter or Module to buffer '{name}'."
                )

            object.__setattr__(self, name, value)
            return
        if registered is None or name == "_params":
            return

        if isinstance(value, (Parameter, Module)):
            registered.add(name)
        else:
            registered.discard(name)

    def __delattr__(self, name):
        """
        Remove an attribute and its registration.
        """

        # Delete first to avoid changing registration
        # if deletion fails.
        object.__delattr__(self, name)

        registered = self.__dict__.get("_params")
        buffers = self.__dict__.get("_buffers")

        if buffers is not None:
            buffers.pop(name, None)
        if registered is not None:
            registered.discard(name)

    def parameters(self):
        """
        Recursively yield all unique Parameters
        owned by this Module and its child Modules.
        """

        seen_parameters = set()
        seen_modules = set()

        yield from self._parameters_recursive(
            seen_parameters,
            seen_modules
        )

    def _parameters_recursive(self, seen_parameters, seen_modules):
        """
        Internal recursive parameter traversal.
        """

        module_id = id(self)

        # Prevent circular Module references.
        if module_id in seen_modules:
            return

        seen_modules.add(module_id)

        for name in sorted(self._params):
            value = getattr(self, name)

            if isinstance(value, Parameter):

                parameter_id = id(value)

                # Avoid returning shared Parameters more than once.
                if parameter_id not in seen_parameters:
                    seen_parameters.add(parameter_id)
                    yield value

            elif isinstance(value, Module):

                yield from value._parameters_recursive(
                    seen_parameters,
                    seen_modules
                )

    def named_parameters(self, prefix=""):
        """
        Recursively yield (name, Parameter) pairs.
        """

        seen_parameters = set()
        seen_modules = set()

        yield from self._named_parameters_recursive(
            prefix,
            seen_parameters,
            seen_modules
        )

    def _named_parameters_recursive(
        self,
        prefix,
        seen_parameters,
        seen_modules
    ):
        module_id = id(self)

        if module_id in seen_modules:
            return

        seen_modules.add(module_id)

        for name in sorted(self._params):
            value = getattr(self, name)

            full_name = (
                f"{prefix}.{name}" if prefix else name
            )

            if isinstance(value, Parameter):

                parameter_id = id(value)

                if parameter_id not in seen_parameters:
                    seen_parameters.add(parameter_id)
                    yield full_name, value

            elif isinstance(value, Module):

                yield from value._named_parameters_recursive(
                    full_name,
                    seen_parameters,
                    seen_modules
                )

    def train(self, mode=True):
        """
        Set this Module and all child Modules
        to training or evaluation mode.
        """

        if not isinstance(mode, bool):
            raise ValueError("mode must be a boolean.")

        self.training = mode

        for name in tuple(self._params):
            value = getattr(self, name, None)

            if isinstance(value, Module):
                value.train(mode)

        return self

    def eval(self):
        """
        Set this Module and all child Modules
        to evaluation mode.
        """

        return self.train(False)

    def forward(self, *inputs, **kwargs):
        """
        Define the computation performed by this Module.

        Subclasses must override this method.
        """

        raise NotImplementedError(
            f"{self.__class__.__name__} must implement forward()."
        )

    def __call__(self, *inputs, **kwargs):
        """
        Execute the forward pass.
        """

        return self.forward(*inputs, **kwargs)
    def register_buffer(self, name, tensor, persistent=True):
        """
        Register a buffer that is not considered a Parameter.

        Buffers are included in buffers() and named_buffers().
        """

        if not isinstance(name, str) or not name:
            raise ValueError("Buffer name must be a non-empty string.")

        if "." in name:
            raise ValueError("Buffer name cannot contain '.'.")

        if name in self._params:
            raise KeyError(
                f"'{name}' is already registered as a Parameter or Module."
            )

        if name in self._buffers:
            raise KeyError(
                f"Buffer '{name}' is already registered."
            )

        if not isinstance(persistent, bool):
            raise TypeError("persistent must be a boolean.")

        object.__setattr__(self, name, tensor)

        self._buffers[name] = persistent


    def buffers(self):
        """Return all registered buffers recursively."""

        yield from (
            buffer
            for _, buffer in self.named_buffers()
        )


    def named_buffers(self, prefix=""):
        """Return registered buffers with their names."""

        seen_buffers = set()
        seen_modules = set()

        yield from self._named_buffers_recursive(
            prefix,
            seen_buffers,
            seen_modules
        )


    def _named_buffers_recursive(
        self,
        prefix,
        seen_buffers,
        seen_modules
    ):
        module_id = id(self)

        if module_id in seen_modules:
            return

        seen_modules.add(module_id)

        for name in sorted(self._buffers):
            buffer = getattr(self, name)

            if buffer is None:
                continue

            buffer_id = id(buffer)

            if buffer_id in seen_buffers:
                continue

            seen_buffers.add(buffer_id)

            full_name = (
                f"{prefix}.{name}" if prefix else name
            )

            yield full_name, buffer

        for name in sorted(self._params):
            value = getattr(self, name)

            if isinstance(value, Module):
                full_name = (
                    f"{prefix}.{name}" if prefix else name
                )

                yield from value._named_buffers_recursive(
                    full_name,
                    seen_buffers,
                    seen_modules
                )

    def state_dict(self):
        """
        Return a dictionary containing:
        - All named Parameters.
        - Persistent buffers only.

        Values are copied to avoid modifying the Module
        when the returned state dictionary is changed.
        """

        state = {}

        # Save Parameters using their registered names.
        for name, parameter in self.named_parameters():
            state[name] = parameter.data.copy()

        # Save persistent buffers recursively.
        seen_modules = set()

        def collect_buffers(module, prefix=""):
            module_id = id(module)

            if module_id in seen_modules:
                return

            seen_modules.add(module_id)

            for name in sorted(module._buffers):
                persistent = module._buffers[name]

                if not persistent:
                    continue

                buffer = getattr(module, name)

                full_name = (
                    f"{prefix}.{name}" if prefix else name
                )

                if isinstance(buffer, Tensor):
                    state[full_name] = buffer.data.copy()
                else:
                    state[full_name] = copy.deepcopy(buffer)

            for name in sorted(module._params):
                child = getattr(module, name)

                if isinstance(child, Module):
                    child_prefix = (
                        f"{prefix}.{name}" if prefix else name
                    )

                    collect_buffers(child, child_prefix)

        collect_buffers(self)

        return state

    def load_state_dict(self, state_dict, strict=True):
        """
        Load Parameters and persistent buffers from a state dictionary.

        Args:
            state_dict: Dictionary returned by state_dict().
            strict: If True, require exact key matching.

        Raises:
            TypeError: If state_dict or strict has an invalid type.
            RuntimeError: If keys or shapes are incompatible.
        """

        if not isinstance(state_dict, dict):
            raise TypeError("state_dict must be a dictionary.")

        if not isinstance(strict, bool):
            raise TypeError("strict must be a boolean.")

        # Collect current Parameters.
        parameters = dict(self.named_parameters())

        # Collect persistent buffers while retaining their owners.
        # Each entry contains:
        # (full_name, owner_module, local_name, buffer_value)
        persistent_buffers = []
        seen_modules = set()

        def collect_buffers(module, prefix=""):
            module_id = id(module)

            if module_id in seen_modules:
                return

            seen_modules.add(module_id)

            for local_name in sorted(module._buffers):
                if not module._buffers[local_name]:
                    continue

                full_name = (
                    f"{prefix}.{local_name}"
                    if prefix else local_name
                )

                buffer_value = getattr(module, local_name)

                persistent_buffers.append(
                    (
                        full_name,
                        module,
                        local_name,
                        buffer_value,
                    )
                )

            for child_name in sorted(module._params):
                child = getattr(module, child_name)

                if isinstance(child, Module):
                    child_prefix = (
                        f"{prefix}.{child_name}"
                        if prefix else child_name
                    )

                    collect_buffers(child, child_prefix)

        collect_buffers(self)

        # Build the expected state using registered names.
        expected = set(parameters.keys())

        expected.update(
            name
            for name, _, _, _ in persistent_buffers
        )

        provided = set(state_dict.keys())

        missing_keys = expected - provided
        unexpected_keys = provided - expected

        if strict and (missing_keys or unexpected_keys):
            messages = []

            if missing_keys:
                messages.append(
                    f"Missing keys: {sorted(missing_keys)}"
                )

            if unexpected_keys:
                messages.append(
                    f"Unexpected keys: {sorted(unexpected_keys)}"
                )

            raise RuntimeError(
                "Error(s) in loading state_dict: "
                + "; ".join(messages)
            )

        # Prepare all updates before modifying the Module.
        # This prevents partial loading if a shape is invalid.
        parameter_updates = []
        buffer_updates = []

        for name, parameter in parameters.items():
            if name not in state_dict:
                continue

            value = np.asarray(
                state_dict[name],
                dtype=np.float64,
            )

            if value.shape != parameter.data.shape:
                raise RuntimeError(
                    f"Shape mismatch for Parameter '{name}': "
                    f"expected {parameter.data.shape}, "
                    f"got {value.shape}."
                )

            parameter_updates.append(
                (parameter, value.copy())
            )

        for name, owner, local_name, current_buffer in persistent_buffers:
            if name not in state_dict:
                continue

            incoming_value = state_dict[name]

            if isinstance(current_buffer, Tensor):
                current_data = current_buffer.data
            else:
                current_data = np.asarray(current_buffer)

            incoming_array = np.asarray(incoming_value)

            if incoming_array.shape != current_data.shape:
                raise RuntimeError(
                    f"Shape mismatch for Buffer '{name}': "
                    f"expected {current_data.shape}, "
                    f"got {incoming_array.shape}."
                )

            if isinstance(current_buffer, Tensor):
                new_value = incoming_array.astype(
                    np.float64,
                    copy=True,
                )
            elif isinstance(current_buffer, np.ndarray):
                new_value = np.array(
                    incoming_value,
                    dtype=current_buffer.dtype,
                    copy=True,
                )
            else:
                new_value = copy.deepcopy(incoming_value)

            # Keep the owning Module and local name.
            # Do not search later by comparing buffer values or identity.
            buffer_updates.append(
                (owner, local_name, new_value)
            )

        # Apply Parameter updates without replacing Parameter objects.
        for parameter, value in parameter_updates:
            parameter.data[...] = value

        # Apply Buffer updates using their original owners and names.
        for owner, local_name, value in buffer_updates:
            setattr(owner, local_name, value)

        return self
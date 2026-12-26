
from core.parameter import Parameter


class Module:

    def __init__(self):
        # Stores names of registered Parameters and child Modules.
        object.__setattr__(self, "_params", set())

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

from core.parameter import Parameter


class Module:

    def __init__(self):
        # Store names of registered Parameters and child Modules.
        object.__setattr__(self, "_params", set())

        # Default mode is training.
        self.training = True

    def __setattr__(self, name, value):
        registered = self.__dict__.get("_params")

        if registered is not None:
            if isinstance(value, (Parameter, Module)):
                registered.add(name)
            else:
                # Remove registration if an attribute is replaced
                # with an ordinary value.
                registered.discard(name)

        object.__setattr__(self, name, value)

    def __delattr__(self, name):
        registered = self.__dict__.get("_params")

        if registered is not None:
            registered.discard(name)

        object.__delattr__(self, name)

    def parameters(self):
        """
        Recursively yield all Parameters owned by this Module
        and its child Modules.
        """
        for name in self._params:
            value = getattr(self, name)

            if isinstance(value, Parameter):
                yield value

            elif isinstance(value, Module):
                yield from value.parameters()

    def train(self, mode=True):
        """
        Set this Module and all child Modules to training/evaluation mode.
        """
        if not isinstance(mode, bool):
            raise ValueError("mode must be a boolean.")

        self.training = mode

        for name in self._params:
            value = getattr(self, name)

            if isinstance(value, Module):
                value.train(mode)

        return self

    def eval(self):
        """Set this Module and all child Modules to evaluation mode."""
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
        return self.forward(*inputs, **kwargs)
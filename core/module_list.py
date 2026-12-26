
from core.module import Module


class ModuleList(Module):
    """
    Holds child Modules in a list.

    Modules are automatically registered so that parameters(),
    train(), and eval() work recursively.
    """

    def __init__(self, modules=None):
        super().__init__()

        object.__setattr__(self, "_modules", [])

        if modules is not None:
            self.extend(modules)

    @staticmethod
    def _validate_module(module):
        if not isinstance(module, Module):
            raise TypeError(
                "ModuleList only accepts instances of Module, "
                f"got {type(module).__name__}."
            )

    def _rebuild(self):
        """
        Synchronize numeric Module attributes with the internal list.
        """

        # Remove previous registered child Modules.
        for name in tuple(self._params):
            value = getattr(self, name, None)

            if isinstance(value, Module):
                object.__delattr__(self, name)
                self._params.discard(name)

        # Register Modules using numeric attribute names.
        for index, module in enumerate(self._modules):
            setattr(self, str(index), module)

    def append(self, module):
        """Append a Module to the end of the list."""

        self._validate_module(module)

        self._modules.append(module)
        setattr(self, str(len(self._modules) - 1), module)

        return self

    def extend(self, modules):
        """Append multiple Modules."""

        modules = list(modules)

        for module in modules:
            self._validate_module(module)

        for module in modules:
            self.append(module)

        return self

    def insert(self, index, module):
        """Insert a Module at the specified index."""

        self._validate_module(module)

        self._modules.insert(index, module)
        self._rebuild()

        return self

    def pop(self, index=-1):
        """Remove and return a Module."""

        module = self._modules.pop(index)
        self._rebuild()

        return module

    def remove(self, module):
        """Remove the first occurrence of a Module."""

        self._modules.remove(module)
        self._rebuild()

        return self

    def clear(self):
        """Remove all Modules."""

        self._modules.clear()
        self._rebuild()

        return self

    def __getitem__(self, index):
        """Retrieve a Module or a sliced ModuleList."""

        result = self._modules[index]

        if isinstance(index, slice):
            return ModuleList(result)

        return result

    def __setitem__(self, index, module):
        """Replace one or more Modules."""

        if isinstance(index, slice):
            modules = list(module)

            for item in modules:
                self._validate_module(item)

            self._modules[index] = modules

        else:
            self._validate_module(module)
            self._modules[index] = module

        self._rebuild()

    def __delitem__(self, index):
        """Delete a Module or a slice of Modules."""

        del self._modules[index]
        self._rebuild()

    def __len__(self):
        return len(self._modules)

    def __iter__(self):
        return iter(self._modules)

    def __contains__(self, module):
        return module in self._modules

    def __repr__(self):
        modules_repr = ",\n".join(
            f"  ({index}): {module!r}"
            for index, module in enumerate(self._modules)
        )

        return (
            f"{self.__class__.__name__}(\n"
            f"{modules_repr}\n"
            f")"
        )

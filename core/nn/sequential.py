from core.module import Module
from core.module_list import ModuleList


class Sequential(Module):
    """
    A sequential container that executes Modules in order.

    The output of each Module is passed as input
    to the next Module.
    """

    def __init__(self, *modules):
        super().__init__()

        # Support Sequential([layer1, layer2])
        # and Sequential(layer1, layer2).
        if (
            len(modules) == 1
            and not isinstance(modules[0], Module)
        ):
            try:
                modules = tuple(modules[0])
            except TypeError:
                raise TypeError(
                    "Sequential expects Module instances "
                    "or an iterable of Modules."
                )

        # ModuleList handles registration and management.
        self.layers = ModuleList(modules)

    def forward(self, x):
        """
        Pass the input through all Modules sequentially.
        """

        for module in self.layers:
            x = module(x)

        return x

    def append(self, module):
        """Append a Module to the sequence."""

        self.layers.append(module)
        return self

    def extend(self, modules):
        """Append multiple Modules."""

        self.layers.extend(modules)
        return self

    def insert(self, index, module):
        """Insert a Module at the specified index."""

        self.layers.insert(index, module)
        return self

    def pop(self, index=-1):
        """Remove and return a Module."""

        return self.layers.pop(index)

    def __getitem__(self, index):
        """
        Retrieve a Module or a Sequential slice.
        """

        result = self.layers[index]

        if isinstance(index, slice):
            return Sequential(*result)

        return result
    def __len__(self):
        return len(self.layers)

    def __iter__(self):
        return iter(self.layers)

    def __repr__(self):
        modules_repr = ",\n".join(
            f"  ({index}): {module!r}"
            for index, module in enumerate(self.layers)
        )

        return (
            f"{self.__class__.__name__}(\n"
            f"{modules_repr}\n"
            f")"
        )
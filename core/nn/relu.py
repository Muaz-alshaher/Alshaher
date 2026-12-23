
from core.module import Module
from core.tensor import Tensor
from core.operations import ReLUFunction


class ReLU(Module):
    def forward(self, x):
        if not isinstance(x, Tensor):
            raise TypeError("ReLU input must be a Tensor.")

        return ReLUFunction.apply(x)

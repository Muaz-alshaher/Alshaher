

import math
import numpy as np

from core.module import Module
from core.parameter import Parameter
from core.operations import MatMul
from core.tensor import Tensor


class Linear(Module):
    def __init__(self, in_features, out_features, bias=True):
        super().__init__()

        if not isinstance(in_features, int) or isinstance(in_features, bool):
            raise TypeError("in_features must be an integer.")

        if not isinstance(out_features, int) or isinstance(out_features, bool):
            raise TypeError("out_features must be an integer.")

        if in_features <= 0 or out_features <= 0:
            raise ValueError("Features must be positive integers.")

        self.in_features = in_features
        self.out_features = out_features

        # Initialize weights using a uniform distribution.
        bound = 1.0 / math.sqrt(in_features)

        weight_data = np.random.uniform(
            -bound,
            bound,
            size=(in_features, out_features)
        )

        self.weight = Parameter(weight_data)

        # Bias is optional.
        if bias:
            bias_data = np.random.uniform(
                -bound,
                bound,
                size=(out_features,)
            )
            self.bias = Parameter(bias_data)
        else:
            self.bias = None

    def forward(self, x):
        if not isinstance(x, Tensor):
            raise TypeError("Linear input must be a Tensor.")

        if x.ndim < 2:
            raise ValueError(
                "Linear currently expects batched input "
                "with at least 2 dimensions."
            )

        if x.shape[-1] != self.in_features:
            raise ValueError(
                f"Expected input with {self.in_features} features, "
                f"but received {x.shape[-1]}."
            )

        output = MatMul.apply(x, self.weight)

        if self.bias is not None:
            output = output + self.bias

        return output

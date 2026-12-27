
import math
import numpy as np

from core.module import Module
from core.parameter import Parameter
from core.tensor import Tensor

from core.operations import (
    MatMul,
    Transpose,
    Tanh,
    ReLUFunction,
    Reshape,
)


class RNNCell(Module):

    def __init__(
        self,
        input_size,
        hidden_size,
        bias=True,
        nonlinearity="tanh",
    ):
        super().__init__()

        if not isinstance(input_size, int) or isinstance(input_size, bool):
            raise TypeError("input_size must be an integer.")

        if not isinstance(hidden_size, int) or isinstance(hidden_size, bool):
            raise TypeError("hidden_size must be an integer.")

        if input_size <= 0 or hidden_size <= 0:
            raise ValueError(
                "input_size and hidden_size must be positive."
            )

        if not isinstance(bias, bool):
            raise TypeError("bias must be a boolean.")

        if nonlinearity not in ("tanh", "relu"):
            raise ValueError(
                "nonlinearity must be 'tanh' or 'relu'."
            )

        self.input_size = input_size
        self.hidden_size = hidden_size
        self.nonlinearity = nonlinearity

        bound = 1.0 / math.sqrt(hidden_size)

        # Input-to-Hidden weights.
        self.weight_ih = Parameter(
            np.random.uniform(
                -bound,
                bound,
                size=(hidden_size, input_size),
            )
        )

        # Hidden-to-Hidden weights.
        self.weight_hh = Parameter(
            np.random.uniform(
                -bound,
                bound,
                size=(hidden_size, hidden_size),
            )
        )

        # Optional biases.
        if bias:
            self.bias_ih = Parameter(
                np.random.uniform(
                    -bound,
                    bound,
                    size=(hidden_size,),
                )
            )

            self.bias_hh = Parameter(
                np.random.uniform(
                    -bound,
                    bound,
                    size=(hidden_size,),
                )
            )
        else:
            self.bias_ih = None
            self.bias_hh = None

    def forward(self, input, hidden=None):

        if not isinstance(input, Tensor):
            raise TypeError("RNNCell input must be a Tensor.")

        if input.ndim not in (1, 2):
            raise ValueError(
                "RNNCell input must have 1 or 2 dimensions."
            )

        if input.shape[-1] != self.input_size:
            raise ValueError(
                f"Expected input with {self.input_size} features, "
                f"but received {input.shape[-1]}."
            )

        # Support both unbatched and batched inputs.
        unbatched = input.ndim == 1

        if unbatched:
            batch_size = 1

            input = Reshape.apply(
                input,
                Tensor((1, self.input_size), requires_grad=False),
            )
        else:
            batch_size = input.shape[0]

            if batch_size == 0:
                raise ValueError("Batch size must be positive.")

        # Initialize hidden state when not provided.
        if hidden is None:
            hidden_shape = (batch_size, self.hidden_size)

            hidden = Tensor(
                np.zeros(hidden_shape, dtype=np.float64),
                requires_grad=False,
            )

        else:
            if not isinstance(hidden, Tensor):
                raise TypeError(
                    "RNNCell hidden state must be a Tensor."
                )

            if hidden.ndim != (1 if unbatched else 2):
                raise ValueError(
                    "Input and hidden state must have matching "
                    "dimensionality."
                )

            if unbatched:
                if hidden.shape != (self.hidden_size,):
                    raise ValueError(
                        f"Expected hidden shape ({self.hidden_size},), "
                        f"but received {hidden.shape}."
                    )

                hidden = Reshape.apply(
                    hidden,
                    Tensor(
                        (1, self.hidden_size),
                        requires_grad=False,
                    ),
                )

            elif hidden.shape != (batch_size, self.hidden_size):
                raise ValueError(
                    f"Expected hidden shape "
                    f"({batch_size}, {self.hidden_size}), "
                    f"but received {hidden.shape}."
                )

        # Input-to-Hidden transformation.
        input_linear = MatMul.apply(
            input,
            Transpose.apply(self.weight_ih),
        )

        # Hidden-to-Hidden transformation.
        hidden_linear = MatMul.apply(
            hidden,
            Transpose.apply(self.weight_hh),
        )

        # Combine both transformations.
        output = input_linear + hidden_linear

        if self.bias_ih is not None:
            output = output + self.bias_ih
            output = output + self.bias_hh

        # Apply activation function.
        if self.nonlinearity == "tanh":
            output = Tanh.apply(output)
        else:
            output = ReLUFunction.apply(output)

        # Restore the original input dimensionality.
        if unbatched:
            output = Reshape.apply(
                output,
                Tensor(
                    (self.hidden_size,),
                    requires_grad=False,
                ),
            )

        return output

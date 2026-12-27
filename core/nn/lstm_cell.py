import math
import numpy as np

from core.module import Module
from core.parameter import Parameter
from core.tensor import Tensor

from core.operations import (
    MatMul,
    Sigmoid,
    Tanh,
    Reshape,
)


class LSTMCell(Module):

    def __init__(
        self,
        input_size,
        hidden_size,
        bias=True,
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

        self.input_size = input_size
        self.hidden_size = hidden_size
        self.use_bias = bias

        bound = 1.0 / math.sqrt(hidden_size)

        # Input-to-hidden weights.
        self.weight_ii = self._init_weight(input_size, hidden_size, bound)
        self.weight_if = self._init_weight(input_size, hidden_size, bound)
        self.weight_ig = self._init_weight(input_size, hidden_size, bound)
        self.weight_io = self._init_weight(input_size, hidden_size, bound)

        # Hidden-to-hidden weights.
        self.weight_hi = self._init_weight(hidden_size, hidden_size, bound)
        self.weight_hf = self._init_weight(hidden_size, hidden_size, bound)
        self.weight_hg = self._init_weight(hidden_size, hidden_size, bound)
        self.weight_ho = self._init_weight(hidden_size, hidden_size, bound)

        # Gate biases.
        if bias:
            self.bias_i = self._init_bias(hidden_size, bound)
            self.bias_f = self._init_bias(hidden_size, bound)
            self.bias_g = self._init_bias(hidden_size, bound)
            self.bias_o = self._init_bias(hidden_size, bound)
        else:
            self.bias_i = None
            self.bias_f = None
            self.bias_g = None
            self.bias_o = None

    @staticmethod
    def _init_weight(in_features, out_features, bound):
        return Parameter(
            np.random.uniform(
                -bound,
                bound,
                size=(in_features, out_features),
            )
        )

    @staticmethod
    def _init_bias(hidden_size, bound):
        return Parameter(
            np.random.uniform(
                -bound,
                bound,
                size=(hidden_size,),
            )
        )

    def _gate(self, input, hidden, weight_ih, weight_hh, bias):
        input_part = MatMul.apply(input, weight_ih)
        hidden_part = MatMul.apply(hidden, weight_hh)

        result = input_part + hidden_part

        if bias is not None:
            result = result + bias

        return result

    def forward(self, input, hx=None):

        # Validate input.
        if not isinstance(input, Tensor):
            raise TypeError("LSTMCell input must be a Tensor.")

        if input.ndim not in (1, 2):
            raise ValueError(
                "LSTMCell input must have 1 or 2 dimensions."
            )

        if input.shape[-1] != self.input_size:
            raise ValueError(
                f"Expected input with {self.input_size} features, "
                f"but received {input.shape[-1]}."
            )

        # Handle unbatched and batched input.
        unbatched = input.ndim == 1

        if unbatched:
            batch_size = 1

            input = Reshape.apply(
                input,
                Tensor(
                    (1, self.input_size),
                    requires_grad=False,
                ),
            )
        else:
            batch_size = input.shape[0]

            if batch_size == 0:
                raise ValueError("Batch size must be positive.")

        # Initialize hidden and cell states.
        if hx is None:
            state_shape = (batch_size, self.hidden_size)

            hidden = Tensor(
                np.zeros(state_shape, dtype=np.float64),
                requires_grad=False,
            )

            cell = Tensor(
                np.zeros(state_shape, dtype=np.float64),
                requires_grad=False,
            )

        else:
            if not isinstance(hx, (tuple, list)) or len(hx) != 2:
                raise TypeError(
                    "hx must be a tuple (hidden, cell)."
                )

            hidden, cell = hx

            if not isinstance(hidden, Tensor):
                raise TypeError(
                    "Hidden state must be a Tensor."
                )

            if not isinstance(cell, Tensor):
                raise TypeError(
                    "Cell state must be a Tensor."
                )

            expected_ndim = 1 if unbatched else 2

            if hidden.ndim != expected_ndim:
                raise ValueError(
                    "Hidden state dimensionality must match input."
                )

            if cell.ndim != expected_ndim:
                raise ValueError(
                    "Cell state dimensionality must match input."
                )

            if hidden.shape != (
                (self.hidden_size,)
                if unbatched
                else (batch_size, self.hidden_size)
            ):
                raise ValueError(
                    "Invalid hidden state shape."
                )

            if cell.shape != (
                (self.hidden_size,)
                if unbatched
                else (batch_size, self.hidden_size)
            ):
                raise ValueError(
                    "Invalid cell state shape."
                )

            if unbatched:
                hidden = Reshape.apply(
                    hidden,
                    Tensor(
                        (1, self.hidden_size),
                        requires_grad=False,
                    ),
                )

                cell = Reshape.apply(
                    cell,
                    Tensor(
                        (1, self.hidden_size),
                        requires_grad=False,
                    ),
                )

        # Input gate.
        input_gate = self._gate(
            input,
            hidden,
            self.weight_ii,
            self.weight_hi,
            self.bias_i,
        )
        input_gate = Sigmoid.apply(input_gate)

        # Forget gate.
        forget_gate = self._gate(
            input,
            hidden,
            self.weight_if,
            self.weight_hf,
            self.bias_f,
        )
        forget_gate = Sigmoid.apply(forget_gate)

        # Candidate cell state.
        candidate = self._gate(
            input,
            hidden,
            self.weight_ig,
            self.weight_hg,
            self.bias_g,
        )
        candidate = Tanh.apply(candidate)

        # Output gate.
        output_gate = self._gate(
            input,
            hidden,
            self.weight_io,
            self.weight_ho,
            self.bias_o,
        )
        output_gate = Sigmoid.apply(output_gate)

        # Update cell state.
        new_cell = (
            forget_gate * cell
            + input_gate * candidate
        )

        # Update hidden state.
        new_hidden = (
            output_gate * Tanh.apply(new_cell)
        )

        # Restore original dimensionality.
        if unbatched:
            shape_h = Tensor(
                (self.hidden_size,),
                requires_grad=False,
            )

            new_hidden = Reshape.apply(new_hidden, shape_h)

            shape_c = Tensor(
                (self.hidden_size,),
                requires_grad=False,
            )

            new_cell = Reshape.apply(new_cell, shape_c)

        return new_hidden, new_cell

import numpy as np

from core.module import Module
from core.tensor import Tensor
from core.operations import (
    SelectTime,
    StackTime,
    Reshape,
)
from core.nn.rnn_cell import RNNCell


class RNN(Module):
    """
    Recurrent Neural Network layer.

    Input:
        (batch_size, sequence_length, input_size)

    Returns:
        output: (batch_size, sequence_length, hidden_size)
        h_n:    (batch_size, hidden_size)
    """

    def __init__(
        self,
        input_size,
        hidden_size,
        bias=True,
        nonlinearity="tanh",
    ):
        super().__init__()

        self.input_size = input_size
        self.hidden_size = hidden_size

        self.cell = RNNCell(
            input_size=input_size,
            hidden_size=hidden_size,
            bias=bias,
            nonlinearity=nonlinearity,
        )

    def forward(self, input, hx=None):

        if not isinstance(input, Tensor):
            raise TypeError("RNN input must be a Tensor.")

        if input.ndim not in (2, 3):
            raise ValueError(
                "RNN input must be 2D or 3D."
            )

        unbatched = input.ndim == 2

        if unbatched:
            # (sequence_length, input_size)
            # -> (1, sequence_length, input_size)
            input = Reshape.apply(
                input,
                Tensor(
                    (1, input.shape[0], input.shape[1]),
                    requires_grad=False,
                ),
            )

        batch_size, sequence_length, features = input.shape

        if batch_size == 0 or sequence_length == 0:
            raise ValueError(
                "Batch size and sequence length must be positive."
            )

        if features != self.input_size:
            raise ValueError(
                f"Expected input_size={self.input_size}, "
                f"got {features}."
            )

        # Validate initial hidden state.
        if hx is not None:
            if not isinstance(hx, Tensor):
                raise TypeError("hx must be a Tensor.")

            if unbatched:
                if hx.shape != (self.hidden_size,):
                    raise ValueError(
                        "Invalid initial hidden state shape."
                    )

                hx = Reshape.apply(
                    hx,
                    Tensor(
                        (1, self.hidden_size),
                        requires_grad=False,
                    ),
                )

            elif hx.shape != (batch_size, self.hidden_size):
                raise ValueError(
                    "Invalid initial hidden state shape."
                )

        hidden = hx

        outputs = []

        # Process the sequence timestep by timestep.
        for timestep in range(sequence_length):

            current_input = SelectTime.apply(
                input,
                Tensor(timestep, requires_grad=False),
            )

            hidden = self.cell(current_input, hidden)

            outputs.append(hidden)

        # Combine all hidden states.
        output = StackTime.apply(*outputs)

        # Restore unbatched output shapes.
        if unbatched:
            output = Reshape.apply(
                output,
                Tensor(
                    (sequence_length, self.hidden_size),
                    requires_grad=False,
                ),
            )

            hidden = Reshape.apply(
                hidden,
                Tensor(
                    (self.hidden_size,),
                    requires_grad=False,
                ),
            )

        return output, hidden


from core.module import Module
from core.tensor import Tensor
from core.operations import (
    SelectTime,
    StackTime,
    Reshape,
)
from core.nn.lstm_cell import LSTMCell


class LSTM(Module):
    """
    Long Short-Term Memory layer.

    Input:
        (batch_size, sequence_length, input_size)

    Returns:
        output: (batch_size, sequence_length, hidden_size)
        (h_n, c_n): final hidden and cell states
    """

    def __init__(
        self,
        input_size,
        hidden_size,
        bias=True,
    ):
        super().__init__()

        self.input_size = input_size
        self.hidden_size = hidden_size

        self.cell = LSTMCell(
            input_size=input_size,
            hidden_size=hidden_size,
            bias=bias,
        )

    def forward(self, input, hx=None):

        if not isinstance(input, Tensor):
            raise TypeError("LSTM input must be a Tensor.")

        if input.ndim not in (2, 3):
            raise ValueError(
                "LSTM input must be 2D or 3D."
            )

        unbatched = input.ndim == 2

        if unbatched:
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

        # Validate initial states.
        if hx is not None:
            if not isinstance(hx, (tuple, list)) or len(hx) != 2:
                raise TypeError(
                    "hx must be a tuple (hidden, cell)."
                )

            hidden, cell = hx

            if not isinstance(hidden, Tensor):
                raise TypeError(
                    "Initial hidden state must be a Tensor."
                )

            if not isinstance(cell, Tensor):
                raise TypeError(
                    "Initial cell state must be a Tensor."
                )

            expected_shape = (
                (self.hidden_size,)
                if unbatched
                else (batch_size, self.hidden_size)
            )

            if hidden.shape != expected_shape:
                raise ValueError(
                    "Invalid initial hidden state shape."
                )

            if cell.shape != expected_shape:
                raise ValueError(
                    "Invalid initial cell state shape."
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

        else:
            hidden = None
            cell = None

        outputs = []

        # Process the sequence timestep by timestep.
        for timestep in range(sequence_length):

            current_input = SelectTime.apply(
                input,
                Tensor(timestep, requires_grad=False),
            )

            hidden, cell = self.cell(
                current_input,
                (hidden, cell) if hidden is not None else None,
            )

            outputs.append(hidden)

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

            cell = Reshape.apply(
                cell,
                Tensor(
                    (self.hidden_size,),
                    requires_grad=False,
                ),
            )

        return output, (hidden, cell)

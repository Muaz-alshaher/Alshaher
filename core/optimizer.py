
import numpy as np

from core.tensor import Tensor
from core.grad_mode import no_grad

class Optimizer:
    """
    Base class for all optimizers.
    """

    def __init__(self, params):

        if isinstance(params, Tensor):
            raise TypeError(
                "params must be an iterable of Tensors, not a Tensor."
            )

        try:
            self.params = list(params)
        except TypeError:
            raise TypeError(
                "params must be an iterable of Tensors."
            )

        if not self.params:
            raise ValueError(
                "Optimizer received an empty parameter list."
            )

        for parameter in self.params:

            if not isinstance(parameter, Tensor):
                raise TypeError(
                    "All optimizer parameters must be Tensors."
                )

            if not parameter.requires_grad:
                raise ValueError(
                    "Optimizer parameters must require gradients."
                )

    def zero_grad(self):
        """
        Reset gradients of all optimized parameters.
        """

        for parameter in self.params:
            parameter.grad = None

    def step(self):
        """
        Update parameters using their gradients.
        """

        raise NotImplementedError(
            "Subclasses must implement step()."
        )


class SGD(Optimizer):
    """
    Stochastic Gradient Descent with optional Momentum.
    """

    def __init__(self, params, lr=0.01, momentum=0.0):
        super().__init__(params)

        if isinstance(lr, bool) or not isinstance(lr, (int, float)):
            raise TypeError("lr must be a number.")

        if not np.isfinite(lr) or lr <= 0:
            raise ValueError("lr must be a positive finite number.")

        if isinstance(momentum, bool) or not isinstance(
            momentum, (int, float)
        ):
            raise TypeError("momentum must be a number.")

        if not np.isfinite(momentum) or not 0 <= momentum < 1:
            raise ValueError("momentum must be in the range [0, 1).")

        self.lr = float(lr)
        self.momentum = float(momentum)

        # One velocity array for each parameter.
        self.velocity = {}

    def step(self):
        with no_grad():
            for parameter in self.params:
                if parameter.grad is None:
                    continue

                gradient = parameter.grad

                if isinstance(gradient, Tensor):
                    gradient = gradient.data

                gradient = np.asarray(
                    gradient,
                    dtype=np.float64
                )

                if gradient.shape != parameter.data.shape:
                    raise ValueError(
                        "Gradient shape does not match parameter shape."
                    )

                if self.momentum == 0.0:
                    parameter.data[...] -= self.lr * gradient
                    continue

                parameter_id = id(parameter)

                if parameter_id not in self.velocity:
                    self.velocity[parameter_id] = np.zeros_like(
                        parameter.data,
                        dtype=np.float64
                    )

                velocity = self.velocity[parameter_id]

                velocity[...] = (
                    self.momentum * velocity + gradient
                )

                parameter.data[...] -= self.lr * velocity
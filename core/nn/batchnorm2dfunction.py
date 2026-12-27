import numpy as np

from core.function import Function
from core.module import Module
from core.parameter import Parameter
from core.tensor import Tensor
from core.operations import SumAxis, Reshape


def _sum_batch_axes(tensor):
    """
    Sum over N, H, W dimensions while keeping dimensions.

    Input:  (N, C, H, W)
    Output: (1, C, 1, 1)
    """
    result = tensor

    for axis in (0, 2, 3):
        result = SumAxis(axis=axis)(result)

    return result


def _reshape_tensor(tensor, shape):
    """
    Reshape while preserving the computational graph.
    """
    shape_tensor = Tensor(
        shape,
        requires_grad=False,
    )

    return Reshape.apply(tensor, shape_tensor)

class BatchNorm2dFunction(Function):
    """
    Batch Normalization operation for 4D input.

    Input:
        x:      (N, C, H, W)
        gamma:  (C,)
        beta:   (C,)
        mean:   (C,)
        var:    (C,)

    Output:
        (N, C, H, W)
    """

    def __init__(self, eps=1e-5, training=True):
        self.eps = eps
        self.training = training

    def forward(self, x, gamma, beta, mean, var):
        if x.ndim != 4:
            raise ValueError(
                "BatchNorm2d expects input shape (N, C, H, W)."
            )

        if gamma.ndim != 1 or beta.ndim != 1:
            raise ValueError("gamma and beta must be 1D arrays.")

        channels = x.shape[1]

        if gamma.shape != (channels,):
            raise ValueError("gamma shape does not match input channels.")

        if beta.shape != (channels,):
            raise ValueError("beta shape does not match input channels.")

        if mean.shape != (channels,) or var.shape != (channels,):
            raise ValueError("mean and var must have shape (C,).")

        # Save values needed during backward.
        self.x_hat = None
        self.inv_std = None
        self.gamma = gamma.copy()

        mean_broadcast = mean.reshape(1, channels, 1, 1)
        var_broadcast = var.reshape(1, channels, 1, 1)

        self.inv_std = 1.0 / np.sqrt(var_broadcast + self.eps)

        self.x_hat = (x - mean_broadcast) * self.inv_std

        gamma_broadcast = gamma.reshape(1, channels, 1, 1)
        beta_broadcast = beta.reshape(1, channels, 1, 1)

        return gamma_broadcast * self.x_hat + beta_broadcast

    def backward(self, grad_output):
        x, gamma, beta, mean, var = self.inputs

        channels = x.shape[1]
        reduction_axes = (0, 2, 3)

        # Gradients for learnable parameters.
        grad_gamma = np.sum(
            grad_output * self.x_hat,
            axis=reduction_axes,
        )

        grad_beta = np.sum(
            grad_output,
            axis=reduction_axes,
        )

        gamma_broadcast = gamma.data.reshape(1, channels, 1, 1)

        if self.training:
            # Number of values normalized per channel.
            m = (
                x.shape[0]
                * x.shape[2]
                * x.shape[3]
            )

            sum_grad = np.sum(
                grad_output,
                axis=reduction_axes,
                keepdims=True,
            )

            sum_grad_xhat = np.sum(
                grad_output * self.x_hat,
                axis=reduction_axes,
                keepdims=True,
            )

            grad_x = (
                gamma_broadcast
                * self.inv_std
                / m
                * (
                    m * grad_output
                    - sum_grad
                    - self.x_hat * sum_grad_xhat
                )
            )

        else:
            # Evaluation uses fixed running statistics.
            grad_x = (
                grad_output
                * gamma_broadcast
                * self.inv_std
            )

        return (
            grad_x,
            grad_gamma,
            grad_beta,
            None,
            None,
        )

    def backward_tensor(self, grad_output):
        x, gamma, beta, mean, var = self.inputs

        channels = x.shape[1]

        m = (
            x.shape[0]
            * x.shape[2]
            * x.shape[3]
        )

        # Reshape affine parameters to (1, C, 1, 1).
        gamma_b = _reshape_tensor(
            gamma,
            (1, channels, 1, 1),
        )

        beta_b = _reshape_tensor(
            beta,
            (1, channels, 1, 1),
        )

        if self.training:
            # Recompute mean using Tensor operations.
            # This keeps the dependency on x in the graph.
            mean_b = (
                _sum_batch_axes(x)
                * (1.0 / m)
            )

            centered_x = x - mean_b

            # Recompute variance using Tensor operations.
            var_b = (
                _sum_batch_axes(centered_x * centered_x)
                * (1.0 / m)
            )

        else:
            # Evaluation statistics are constants.
            mean_b = _reshape_tensor(
                mean,
                (1, channels, 1, 1),
            )

            var_b = _reshape_tensor(
                var,
                (1, channels, 1, 1),
            )

            centered_x = x - mean_b

        # inv_std = 1 / sqrt(var + eps)
        inv_std = (
            var_b + self.eps
        ) ** -0.5

        # Normalized input.
        x_hat = centered_x * inv_std

        # Gradients for gamma and beta.
        grad_gamma = _sum_batch_axes(
            grad_output * x_hat
        )

        grad_beta = _sum_batch_axes(
            grad_output
        )

        grad_gamma = _reshape_tensor(
            grad_gamma,
            (channels,),
        )

        grad_beta = _reshape_tensor(
            grad_beta,
            (channels,),
        )

        if self.training:
            # Mean of incoming gradients.
            mean_grad = (
                _sum_batch_axes(grad_output)
                * (1.0 / m)
            )

            # Mean of gradient * normalized input.
            mean_grad_xhat = (
                _sum_batch_axes(
                    grad_output * x_hat
                )
                * (1.0 / m)
            )

            # Input gradient.
            grad_x = (
                gamma_b
                * inv_std
                * (
                    grad_output
                    - mean_grad
                    - x_hat * mean_grad_xhat
                )
            )

        else:
            # Evaluation uses fixed running statistics.
            grad_x = (
                grad_output
                * gamma_b
                * inv_std
            )

        return (
            grad_x,
            grad_gamma,
            grad_beta,
            None,
            None,
        )


class BatchNorm2d(Module):
    """
    Batch Normalization for 2D feature maps.

    Args:
        num_features: Number of channels.
        eps: Value added to variance for numerical stability.
        momentum: Running statistics update factor.
        affine: Whether to use learnable gamma and beta.
    """

    def __init__(
        self,
        num_features,
        eps=1e-5,
        momentum=0.1,
        affine=True,
    ):
        super().__init__()

        if (
            not isinstance(num_features, int)
            or isinstance(num_features, bool)
        ):
            raise TypeError("num_features must be an integer.")

        if num_features <= 0:
            raise ValueError("num_features must be positive.")

        if eps <= 0:
            raise ValueError("eps must be positive.")

        if not 0 <= momentum <= 1:
            raise ValueError("momentum must be between 0 and 1.")

        if not isinstance(affine, bool):
            raise TypeError("affine must be a boolean.")

        self.num_features = num_features
        self.eps = float(eps)
        self.momentum = float(momentum)
        self.affine = affine

       # Register running statistics as persistent buffers.
        self.register_buffer(
            "running_mean",
            np.zeros(num_features, dtype=np.float64)
        )

        self.register_buffer(
            "running_var",
            np.ones(num_features, dtype=np.float64)
        )

        self.register_buffer(
            "num_batches_tracked",
            0
        )

        if affine:
            self.weight = Parameter(
                np.ones(num_features, dtype=np.float64)
            )

            self.bias = Parameter(
                np.zeros(num_features, dtype=np.float64)
            )
        else:
            self.weight = None
            self.bias = None

    def forward(self, x):
        if not isinstance(x, Tensor):
            raise TypeError("BatchNorm2d input must be a Tensor.")

        if x.ndim != 4:
            raise ValueError(
                "BatchNorm2d expects input shape (N, C, H, W)."
            )

        if x.shape[1] != self.num_features:
            raise ValueError(
                f"Expected {self.num_features} channels, "
                f"got {x.shape[1]}."
            )

        # Calculate or retrieve channel-wise statistics.
        if self.training:
            mean = np.mean(
                x.data,
                axis=(0, 2, 3),
            )

            var = np.var(
                x.data,
                axis=(0, 2, 3),
            )

            self.num_batches_tracked += 1

            # Forward normalization uses biased variance.
            # Running variance uses unbiased variance.
            sample_count = (
                x.shape[0]
                * x.shape[2]
                * x.shape[3]
            )

            if sample_count > 1:
                unbiased_var = (
                    var * sample_count / (sample_count - 1)
                )
            else:
                unbiased_var = var

            self.running_mean = (
                (1.0 - self.momentum) * self.running_mean
                + self.momentum * mean
            )

            self.running_var = (
                (1.0 - self.momentum) * self.running_var
                + self.momentum * unbiased_var
            )

        else:
            mean = self.running_mean
            var = self.running_var

        # Affine parameters.
        if self.affine:
            gamma = self.weight
            beta = self.bias
        else:
            gamma = Tensor(
                np.ones(self.num_features),
                requires_grad=False,
            )

            beta = Tensor(
                np.zeros(self.num_features),
                requires_grad=False,
            )

        # Statistics are constants in the computational graph.
        mean_tensor = Tensor(mean, requires_grad=False)
        var_tensor = Tensor(var, requires_grad=False)

        operation = BatchNorm2dFunction(
            eps=self.eps,
            training=self.training,
        )

        return operation(
            x,
            gamma,
            beta,
            mean_tensor,
            var_tensor,
        )
import math
import numpy as np

from core.function import Function
from core.module import Module
from core.parameter import Parameter
from core.tensor import Tensor


def _pair(value, name):
    """Convert an integer or a pair of integers into a 2D tuple."""
    if isinstance(value, bool):
        raise TypeError(f"{name} must be an integer or a pair of integers.")

    if isinstance(value, int):
        result = (value, value)
    elif (
        isinstance(value, (tuple, list))
        and len(value) == 2
        and all(isinstance(v, int) and not isinstance(v, bool) for v in value)
    ):
        result = tuple(value)
    else:
        raise TypeError(f"{name} must be an integer or a pair of integers.")

    return result


class Conv2dFunction(Function):
    """
    2D convolution operation.

    Input:
        x:      (N, C_in, H, W)
        weight: (C_out, C_in, K_h, K_w)
        bias:   (C_out,)

    Output:
        (N, C_out, H_out, W_out)
    """

    def __init__(self, stride=1, padding=0):
        self.stride = _pair(stride, "stride")
        self.padding = _pair(padding, "padding")

        if any(v <= 0 for v in self.stride):
            raise ValueError("stride values must be positive.")

        if any(v < 0 for v in self.padding):
            raise ValueError("padding values cannot be negative.")

    def forward(self, x, weight, bias):
        if x.ndim != 4:
            raise ValueError("Input must have shape (N, C_in, H, W).")

        if weight.ndim != 4:
            raise ValueError(
                "Weight must have shape (C_out, C_in, K_h, K_w)."
            )

        if bias.ndim != 1:
            raise ValueError("Bias must have shape (C_out,).")

        n, c_in, height, width = x.shape
        c_out, weight_c_in, kernel_h, kernel_w = weight.shape

        if c_in != weight_c_in:
            raise ValueError(
                f"Input has {c_in} channels, but weight expects "
                f"{weight_c_in} channels."
            )

        if bias.shape != (c_out,):
            raise ValueError(
                f"Bias must have shape ({c_out},), got {bias.shape}."
            )

        stride_h, stride_w = self.stride
        pad_h, pad_w = self.padding

        padded_h = height + 2 * pad_h
        padded_w = width + 2 * pad_w

        out_h = (padded_h - kernel_h) // stride_h + 1
        out_w = (padded_w - kernel_w) // stride_w + 1

        if out_h <= 0 or out_w <= 0:
            raise ValueError(
                "Kernel size is too large for the padded input."
            )

        x_padded = np.pad(
            x,
            (
                (0, 0),
                (0, 0),
                (pad_h, pad_h),
                (pad_w, pad_w),
            ),
            mode="constant",
        )

        output = np.zeros(
            (n, c_out, out_h, out_w),
            dtype=np.float64,
        )

        for batch in range(n):
            for out_channel in range(c_out):
                for out_y in range(out_h):
                    for out_x in range(out_w):
                        start_y = out_y * stride_h
                        start_x = out_x * stride_w

                        input_patch = x_padded[
                            batch,
                            :,
                            start_y:start_y + kernel_h,
                            start_x:start_x + kernel_w,
                        ]

                        output[batch, out_channel, out_y, out_x] = (
                            np.sum(input_patch * weight[out_channel])
                            + bias[out_channel]
                        )

        return output

    def backward(self, grad_output):
        x, weight, bias = self.inputs

        x_data = x.data
        weight_data = weight.data

        n, c_in, height, width = x_data.shape
        c_out, _, kernel_h, kernel_w = weight_data.shape

        stride_h, stride_w = self.stride
        pad_h, pad_w = self.padding

        out_h, out_w = grad_output.shape[2:]

        x_padded = np.pad(
            x_data,
            (
                (0, 0),
                (0, 0),
                (pad_h, pad_h),
                (pad_w, pad_w),
            ),
            mode="constant",
        )

        grad_x_padded = np.zeros_like(x_padded)
        grad_weight = np.zeros_like(weight_data)
        grad_bias = np.zeros_like(bias.data)

        for batch in range(n):
            for out_channel in range(c_out):
                for out_y in range(out_h):
                    for out_x in range(out_w):
                        start_y = out_y * stride_h
                        start_x = out_x * stride_w

                        grad = grad_output[
                            batch, out_channel, out_y, out_x
                        ]

                        input_patch = x_padded[
                            batch,
                            :,
                            start_y:start_y + kernel_h,
                            start_x:start_x + kernel_w,
                        ]

                        # Gradient with respect to the filter weights.
                        grad_weight[out_channel] += grad * input_patch

                        # Gradient with respect to the input.
                        grad_x_padded[
                            batch,
                            :,
                            start_y:start_y + kernel_h,
                            start_x:start_x + kernel_w,
                        ] += grad * weight_data[out_channel]

                        # Gradient with respect to the bias.
                        grad_bias[out_channel] += grad

        # Remove the padding from the input gradient.
        grad_x = grad_x_padded[
            :,
            :,
            pad_h:pad_h + height,
            pad_w:pad_w + width,
        ]

        return grad_x, grad_weight, grad_bias

    def backward_tensor(self, grad_output):
        raise NotImplementedError(
            "Conv2d does not support create_graph=True yet."
        )


class Conv2d(Module):
    """
    A 2D convolution layer.

    Args:
        in_channels: Number of input channels.
        out_channels: Number of output channels.
        kernel_size: Integer or (kernel_height, kernel_width).
        stride: Integer or (stride_height, stride_width).
        padding: Integer or (padding_height, padding_width).
        bias: Whether to include a learnable bias.
    """

    def __init__(
        self,
        in_channels,
        out_channels,
        kernel_size,
        stride=1,
        padding=0,
        bias=True,
    ):
        super().__init__()

        for name, value in (
            ("in_channels", in_channels),
            ("out_channels", out_channels),
        ):
            if not isinstance(value, int) or isinstance(value, bool):
                raise TypeError(f"{name} must be an integer.")
            if value <= 0:
                raise ValueError(f"{name} must be positive.")

        if not isinstance(bias, bool):
            raise TypeError("bias must be a boolean.")

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = _pair(kernel_size, "kernel_size")
        self.stride = _pair(stride, "stride")
        self.padding = _pair(padding, "padding")

        if any(v <= 0 for v in self.kernel_size):
            raise ValueError("kernel_size values must be positive.")

        if any(v <= 0 for v in self.stride):
            raise ValueError("stride values must be positive.")

        if any(v < 0 for v in self.padding):
            raise ValueError("padding values cannot be negative.")

        kernel_h, kernel_w = self.kernel_size

        fan_in = in_channels * kernel_h * kernel_w
        bound = 1.0 / math.sqrt(fan_in)

        weight_data = np.random.uniform(
            -bound,
            bound,
            size=(
                out_channels,
                in_channels,
                kernel_h,
                kernel_w,
            ),
        )

        self.weight = Parameter(weight_data)

        if bias:
            bias_data = np.random.uniform(
                -bound,
                bound,
                size=(out_channels,),
            )
            self.bias = Parameter(bias_data)
        else:
            self.bias = None

    def forward(self, x):
        if not isinstance(x, Tensor):
            raise TypeError("Conv2d input must be a Tensor.")

        if x.ndim != 4:
            raise ValueError(
                "Conv2d expects input with shape (N, C_in, H, W)."
            )

        if x.shape[1] != self.in_channels:
            raise ValueError(
                f"Expected {self.in_channels} input channels, "
                f"got {x.shape[1]}."
            )

        if self.bias is None:
            bias = Tensor(
                np.zeros(self.out_channels, dtype=np.float64),
                requires_grad=False,
            )
        else:
            bias = self.bias

        operation = Conv2dFunction(
            stride=self.stride,
            padding=self.padding,
        )

        return operation(x, self.weight, bias)
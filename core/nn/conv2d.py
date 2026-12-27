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


class _Conv2dInputGrad(Function):
    """Computes the gradient with respect to the convolution input."""

    def __init__(self, input_shape, stride, padding, dilation, groups):
        self.input_shape = tuple(input_shape)
        self.stride = stride
        self.padding = padding
        self.dilation = dilation
        self.groups = groups

    def forward(self, grad_output, weight):
        n, c_in, height, width = self.input_shape
        c_out, channels_per_group, kh, kw = weight.shape

        sh, sw = self.stride
        ph, pw = self.padding
        dh, dw = self.dilation

        outputs_per_group = c_out // self.groups
        inputs_per_group = c_in // self.groups

        effective_kernel_h = dh * (kh - 1) + 1
        effective_kernel_w = dw * (kw - 1) + 1

        grad_x_padded = np.zeros(
            (n, c_in, height + 2 * ph, width + 2 * pw)
        )

        out_h, out_w = grad_output.shape[2:]

        for b in range(n):
            for oc in range(c_out):
                group = oc // outputs_per_group
                input_start = group * inputs_per_group

                for oy in range(out_h):
                    for ox in range(out_w):
                        sy = oy * sh
                        sx = ox * sw

                        for ky in range(kh):
                            for kx in range(kw):
                                iy = sy + ky * dh
                                ix = sx + kx * dw

                                grad_x_padded[
                                    b,
                                    input_start:input_start + inputs_per_group,
                                    iy,
                                    ix,
                                ] += (
                                    grad_output[b, oc, oy, ox]
                                    * weight[oc, :, ky, kx]
                                )

        return grad_x_padded[
            :, :, ph:ph + height, pw:pw + width
        ]

    def backward(self, grad_grad_x):
        grad_output, weight = self.inputs

        n, c_in, height, width = self.input_shape
        c_out, channels_per_group, kh, kw = weight.shape

        sh, sw = self.stride
        ph, pw = self.padding
        dh, dw = self.dilation

        outputs_per_group = c_out // self.groups
        inputs_per_group = c_in // self.groups

        out_h, out_w = grad_output.shape[2:]

        grad_grad_output = np.zeros_like(grad_output.data)
        grad_weight = np.zeros_like(weight.data)

        for b in range(n):
            for oc in range(c_out):
                group = oc // outputs_per_group
                input_start = group * inputs_per_group

                for oy in range(out_h):
                    for ox in range(out_w):
                        sy = oy * sh
                        sx = ox * sw

                        for local_ic in range(channels_per_group):
                            ic = input_start + local_ic

                            for ky in range(kh):
                                for kx in range(kw):
                                    iy = sy + ky * dh - ph
                                    ix = sx + kx * dw - pw

                                    if (
                                        0 <= iy < height
                                        and 0 <= ix < width
                                    ):
                                        value = grad_grad_x[
                                            b, ic, iy, ix
                                        ]

                                        grad_grad_output[
                                            b, oc, oy, ox
                                        ] += (
                                            value
                                            * weight.data[
                                                oc, local_ic, ky, kx
                                            ]
                                        )

                                        grad_weight[
                                            oc, local_ic, ky, kx
                                        ] += (
                                            value
                                            * grad_output.data[
                                                b, oc, oy, ox
                                            ]
                                        )

        return grad_grad_output, grad_weight
class _Conv2dWeightGrad(Function):
    """Computes the gradient with respect to convolution weights."""

    def __init__(self, weight_shape, stride, padding, dilation, groups):
        self.weight_shape = tuple(weight_shape)
        self.stride = stride
        self.padding = padding
        self.dilation = dilation
        self.groups = groups

    def forward(self, x, grad_output):
        c_out, channels_per_group, kh, kw = self.weight_shape

        sh, sw = self.stride
        ph, pw = self.padding
        dh, dw = self.dilation

        inputs_per_group = channels_per_group
        outputs_per_group = c_out // self.groups

        effective_kernel_h = dh * (kh - 1) + 1
        effective_kernel_w = dw * (kw - 1) + 1

        x_padded = np.pad(
            x,
            ((0, 0), (0, 0), (ph, ph), (pw, pw))
        )

        grad_weight = np.zeros(self.weight_shape)

        out_h, out_w = grad_output.shape[2:]

        for b in range(x.shape[0]):
            for oc in range(c_out):
                group = oc // outputs_per_group
                input_start = group * inputs_per_group

                for oy in range(out_h):
                    for ox in range(out_w):
                        sy = oy * sh
                        sx = ox * sw

                        patch = x_padded[
                            b,
                            input_start:input_start + inputs_per_group,
                            sy:sy + effective_kernel_h:dh,
                            sx:sx + effective_kernel_w:dw,
                        ]

                        grad_weight[oc] += (
                            grad_output[b, oc, oy, ox] * patch
                        )

        return grad_weight

    def backward(self, grad_grad_weight):
        x, grad_output = self.inputs

        c_out, channels_per_group, kh, kw = self.weight_shape
        n, c_in, height, width = x.shape

        sh, sw = self.stride
        ph, pw = self.padding
        dh, dw = self.dilation

        inputs_per_group = channels_per_group
        outputs_per_group = c_out // self.groups

        effective_kernel_h = dh * (kh - 1) + 1
        effective_kernel_w = dw * (kw - 1) + 1

        x_padded = np.pad(
            x.data,
            ((0, 0), (0, 0), (ph, ph), (pw, pw))
        )

        grad_x_padded = np.zeros_like(x_padded)
        grad_grad_output = np.zeros_like(grad_output.data)

        out_h, out_w = grad_output.shape[2:]

        for b in range(n):
            for oc in range(c_out):
                group = oc // outputs_per_group
                input_start = group * inputs_per_group

                for oy in range(out_h):
                    for ox in range(out_w):
                        sy = oy * sh
                        sx = ox * sw

                        patch = x_padded[
                            b,
                            input_start:input_start + inputs_per_group,
                            sy:sy + effective_kernel_h:dh,
                            sx:sx + effective_kernel_w:dw,
                        ]

                        grad_grad_output[b, oc, oy, ox] = np.sum(
                            patch * grad_grad_weight[oc]
                        )

                        grad_x_padded[
                            b,
                            input_start:input_start + inputs_per_group,
                            sy:sy + effective_kernel_h:dh,
                            sx:sx + effective_kernel_w:dw,
                        ] += (
                            grad_output.data[b, oc, oy, ox]
                            * grad_grad_weight[oc]
                        )

        grad_x = grad_x_padded[
            :, :, ph:ph + height, pw:pw + width
        ]

        return grad_x, grad_grad_output
class _Conv2dBiasGrad(Function):
    """Computes the gradient with respect to convolution bias."""

    def forward(self, grad_output):
        return np.sum(grad_output, axis=(0, 2, 3))

    def backward(self, grad_grad_bias):
        grad_output, = self.inputs

        return np.broadcast_to(
            grad_grad_bias.reshape(1, -1, 1, 1),
            grad_output.shape
        ).copy()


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

    def __init__(self, stride=1, padding=0, dilation=1, groups=1):
        self.stride = _pair(stride, "stride")
        self.padding = _pair(padding, "padding")
        self.dilation = _pair(dilation, "dilation")
        self.groups = groups

        if any(v <= 0 for v in self.stride):
            raise ValueError("stride values must be positive.")

        if any(v < 0 for v in self.padding):
            raise ValueError("padding values cannot be negative.")

        if any(v <= 0 for v in self.dilation):
            raise ValueError("dilation values must be positive.")

        if not isinstance(groups, int) or isinstance(groups, bool):
            raise TypeError("groups must be an integer.")

        if groups <= 0:
            raise ValueError("groups must be positive.")  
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

        if c_in % self.groups != 0:
            raise ValueError(
                "Input channels must be divisible by groups."
            )

        if c_out % self.groups != 0:
            raise ValueError(
                "Output channels must be divisible by groups."
            )

        expected_weight_channels = c_in // self.groups

        if weight_c_in != expected_weight_channels:
            raise ValueError(
                f"Weight expects {weight_c_in} input channels per group, "
                f"but expected {expected_weight_channels}."
            )

        if bias.shape != (c_out,):
            raise ValueError(
                f"Bias must have shape ({c_out},), got {bias.shape}."
            )

        stride_h, stride_w = self.stride
        pad_h, pad_w = self.padding
        dilation_h, dilation_w = self.dilation

        effective_kernel_h = (
            dilation_h * (kernel_h - 1) + 1
        )

        effective_kernel_w = (
            dilation_w * (kernel_w - 1) + 1
        )

        padded_h = height + 2 * pad_h
        padded_w = width + 2 * pad_w

        out_h = (
            (padded_h - effective_kernel_h) // stride_h
        ) + 1

        out_w = (
            (padded_w - effective_kernel_w) // stride_w
        ) + 1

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

        inputs_per_group = c_in // self.groups
        outputs_per_group = c_out // self.groups

        for batch in range(n):
            for out_channel in range(c_out):

                group = out_channel // outputs_per_group
                input_start = group * inputs_per_group

                for out_y in range(out_h):
                    for out_x in range(out_w):
                        start_y = out_y * stride_h
                        start_x = out_x * stride_w

                        input_patch = x_padded[
                            batch,
                            input_start:input_start + inputs_per_group,
                            start_y:start_y + effective_kernel_h:dilation_h,
                            start_x:start_x + effective_kernel_w:dilation_w,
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
        dilation_h, dilation_w = self.dilation

        inputs_per_group = c_in // self.groups
        outputs_per_group = c_out // self.groups

        effective_kernel_h = (
            dilation_h * (kernel_h - 1) + 1
        )

        effective_kernel_w = (
            dilation_w * (kernel_w - 1) + 1
        )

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

                group = out_channel // outputs_per_group
                input_start = group * inputs_per_group

                for out_y in range(out_h):
                    for out_x in range(out_w):

                        start_y = out_y * stride_h
                        start_x = out_x * stride_w

                        grad = grad_output[
                            batch, out_channel, out_y, out_x
                        ]

                        input_patch = x_padded[
                            batch,
                            input_start:input_start + inputs_per_group,
                            start_y:start_y + effective_kernel_h:dilation_h,
                            start_x:start_x + effective_kernel_w:dilation_w,
                        ]

                        # Gradient with respect to weights.
                        grad_weight[out_channel] += grad * input_patch

                        # Gradient with respect to input.
                        grad_x_padded[
                            batch,
                            input_start:input_start + inputs_per_group,
                            start_y:start_y + effective_kernel_h:dilation_h,
                            start_x:start_x + effective_kernel_w:dilation_w,
                        ] += grad * weight_data[out_channel]

                        # Gradient with respect to bias.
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
        x, weight, bias = self.inputs

        grad_x = _Conv2dInputGrad(
            input_shape=x.shape,
            stride=self.stride,
            padding=self.padding,
            dilation=self.dilation,
            groups=self.groups,
        )(grad_output, weight)

        grad_weight = _Conv2dWeightGrad(
            weight_shape=weight.shape,
            stride=self.stride,
            padding=self.padding,
            dilation=self.dilation,
            groups=self.groups,
        )(x, grad_output)
        grad_bias = _Conv2dBiasGrad()(grad_output)

        return grad_x, grad_weight, grad_bias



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
        dilation=1,
        groups=1,
        bias=True,
    ):
        super().__init__()

        for name, value in (
            ("in_channels", in_channels),
            ("out_channels", out_channels),
        ):
            if not isinstance(groups, int) or isinstance(groups, bool):
                raise TypeError("groups must be an integer.")

            if groups <= 0:
                raise ValueError("groups must be positive.")

            if in_channels % groups != 0:
                raise ValueError(
                    "in_channels must be divisible by groups."
                )

            if out_channels % groups != 0:
                raise ValueError(
                    "out_channels must be divisible by groups."
                )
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
        self.dilation = _pair(dilation, "dilation")
        self.groups = groups
        if any(v <= 0 for v in self.dilation):
            raise ValueError("dilation values must be positive.")
        if any(v <= 0 for v in self.kernel_size):
            raise ValueError("kernel_size values must be positive.")

        if any(v <= 0 for v in self.stride):
            raise ValueError("stride values must be positive.")

        if any(v < 0 for v in self.padding):
            raise ValueError("padding values cannot be negative.")

        kernel_h, kernel_w = self.kernel_size

        fan_in = (
            (in_channels // groups)
            * kernel_h
            * kernel_w
        )

        bound = 1.0 / math.sqrt(fan_in)

        weight_data = np.random.uniform(
            -bound,
            bound,
            size=(
                out_channels,
                in_channels // groups,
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
            dilation=self.dilation,
            groups=self.groups
        )

        return operation(x, self.weight, bias)

import numpy as np

from core.function import Function
from core.module import Module


def _pair(value, name):
    if isinstance(value, bool):
        raise TypeError(f"{name} must be an integer or a pair.")

    if isinstance(value, int):
        return (value, value)

    if (
        isinstance(value, (tuple, list))
        and len(value) == 2
        and all(isinstance(v, int) and not isinstance(v, bool) for v in value)
    ):
        return tuple(value)

    raise TypeError(f"{name} must be an integer or a pair.")



# def _scatter_maxpool_gradient(
#     grad_output,
#     indices,
#     padded_shape,
#     kernel_size,
#     stride,
# ):
#     n, channels, out_h, out_w = grad_output.shape
#     kh, kw = kernel_size
#     sh, sw = stride

#     grad_padded = np.zeros(padded_shape, dtype=np.float64)

#     batch_indices = np.arange(n)[:, None]
#     channel_indices = np.arange(channels)[None, :]

#     for oy in range(out_h):
#         for ox in range(out_w):
#             local_indices = indices[:, :, oy, ox]

#             local_y = local_indices // kw
#             local_x = local_indices % kw

#             np.add.at(
#                 grad_padded,
#                 (
#                     batch_indices,
#                     channel_indices,
#                     oy * sh + local_y,
#                     ox * sw + local_x,
#                 ),
#                 grad_output[:, :, oy, ox],
#             )

#     return grad_padded

def _scatter_maxpool_gradient(
    grad_output,
    indices,
    input_shape,
    kernel_size,
    stride,
    padding,
):
    n, channels, height, width = input_shape

    kh, kw = kernel_size
    sh, sw = stride
    ph, pw = padding

    padded_shape = (
        n,
        channels,
        height + 2 * ph,
        width + 2 * pw,
    )

    grad_padded = np.zeros(
        padded_shape,
        dtype=np.float64,
    )

    out_h, out_w = indices.shape[2:]

    batch_indices = np.arange(n)[:, None]
    channel_indices = np.arange(channels)[None, :]

    for oy in range(out_h):
        for ox in range(out_w):
            local_indices = indices[:, :, oy, ox]

            local_y = local_indices // kw
            local_x = local_indices % kw

            np.add.at(
                grad_padded,
                (
                    batch_indices,
                    channel_indices,
                    oy * sh + local_y,
                    ox * sw + local_x,
                ),
                grad_output[:, :, oy, ox],
            )

    return grad_padded[
        :,
        :,
        ph:ph + height,
        pw:pw + width,
    ]


def _gather_maxpool_gradient(
    grad_input,
    indices,
    kernel_size,
    stride,
):
    n, channels, out_h, out_w = indices.shape
    kh, kw = kernel_size
    sh, sw = stride

    result = np.zeros(
        (n, channels, out_h, out_w),
        dtype=np.float64,
    )

    batch_indices = np.arange(n)[:, None]
    channel_indices = np.arange(channels)[None, :]

    for oy in range(out_h):
        for ox in range(out_w):
            local_indices = indices[:, :, oy, ox]

            local_y = local_indices // kw
            local_x = local_indices % kw

            result[:, :, oy, ox] = grad_input[
                batch_indices,
                channel_indices,
                oy * sh + local_y,
                ox * sw + local_x,
            ]

    return result



# class _MaxPoolGather(Function):

#     def __init__(
#         self,
#         indices,
#         kernel_size,
#         stride,
#         padded_shape,
#         padding,
#         input_hw,
#     ):
#         self.indices = indices
#         self.kernel_size = kernel_size
#         self.stride = stride
#         self.padded_shape = padded_shape
#         self.padding = padding
#         self.input_hw = input_hw

#     def forward(self, grad_input):
#         return _gather_maxpool_gradient(
#             grad_input,
#             self.indices,
#             self.kernel_size,
#             self.stride,
#         )

#     def backward(self, grad_output):
#         grad_padded = _scatter_maxpool_gradient(
#             grad_output,
#             self.indices,
#             self.padded_shape,
#             self.kernel_size,
#             self.stride,
#         )

#         ph, pw = self.padding
#         height, width = self.input_hw

#         return grad_padded[:, :, ph:ph + height, pw:pw + width]

#     def backward_tensor(self, grad_output):
#         return _MaxPoolScatter(
#             self.indices,
#             self.padded_shape,
#             self.kernel_size,
#             self.stride,
#             self.padding,
#             self.input_hw,
#         )(grad_output)


# class _MaxPoolScatter(Function):

#     def __init__(
#         self,
#         indices,
#         padded_shape,
#         kernel_size,
#         stride,
#         padding,
#         input_hw,
#     ):
#         self.indices = indices
#         self.padded_shape = padded_shape
#         self.kernel_size = kernel_size
#         self.stride = stride
#         self.padding = padding
#         self.input_hw = input_hw

#     def forward(self, grad_output):
#         grad_padded = _scatter_maxpool_gradient(
#             grad_output,
#             self.indices,
#             self.padded_shape,
#             self.kernel_size,
#             self.stride,
#         )

#         ph, pw = self.padding
#         height, width = self.input_hw

#         return grad_padded[:, :, ph:ph + height, pw:pw + width]

#     def backward(self, grad_grad):
#         ph, pw = self.padding

#         grad_padded = np.pad(
#             grad_grad,
#             (
#                 (0, 0),
#                 (0, 0),
#                 (ph, ph),
#                 (pw, pw),
#             ),
#             mode="constant",
#         )

#         return _gather_maxpool_gradient(
#             grad_padded,
#             self.indices,
#             self.kernel_size,
#             self.stride,
#         )

class _MaxPoolGather(Function):
    """
    Gather gradients from the selected maximum positions.

    This is the backward operation of MaxPool Scatter.
    """

    def __init__(
        self,
        indices,
        kernel_size,
        stride,
        padding,
        input_shape,
    ):
        self.indices = indices
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.input_shape = input_shape

    def forward(self, grad_input):
        n, channels, height, width = self.input_shape

        kh, kw = self.kernel_size
        sh, sw = self.stride
        ph, pw = self.padding

        padded = np.pad(
            grad_input,
            ((0, 0), (0, 0), (ph, ph), (pw, pw)),
            mode="constant",
        )

        out_h, out_w = self.indices.shape[2:]

        result = np.zeros(
            (n, channels, out_h, out_w),
            dtype=np.float64,
        )

        batch_indices = np.arange(n)[:, None]
        channel_indices = np.arange(channels)[None, :]

        for oy in range(out_h):
            for ox in range(out_w):
                local_indices = self.indices[:, :, oy, ox]

                local_y = local_indices // kw
                local_x = local_indices % kw

                result[:, :, oy, ox] = padded[
                    batch_indices,
                    channel_indices,
                    oy * sh + local_y,
                    ox * sw + local_x,
                ]

        return result

    def backward(self, grad_output):
        return _scatter_maxpool_gradient(
            grad_output,
            self.indices,
            self.input_shape,
            self.kernel_size,
            self.stride,
            self.padding,
        )

    def backward_tensor(self, grad_output):
        return _MaxPoolScatter(
            self.indices,
            self.input_shape,
            self.kernel_size,
            self.stride,
            self.padding,
        )(grad_output)


class _MaxPoolScatter(Function):
    """
    Scatter gradients to the selected maximum positions.

    This is the backward operation of MaxPool Gather.
    """

    def __init__(
        self,
        indices,
        input_shape,
        kernel_size,
        stride,
        padding,
    ):
        self.indices = indices
        self.input_shape = input_shape
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding

    def forward(self, grad_output):
        return _scatter_maxpool_gradient(
            grad_output,
            self.indices,
            self.input_shape,
            self.kernel_size,
            self.stride,
            self.padding,
        )

    
    def backward(self, grad_grad):
        gather = _MaxPoolGather(
            self.indices,
            self.kernel_size,
            self.stride,
            self.padding,
            self.input_shape,
        )

        return gather.forward(grad_grad)


    def backward_tensor(self, grad_grad):
        return _MaxPoolGather(
            self.indices,
            self.kernel_size,
            self.stride,
            self.padding,
            self.input_shape,
        )(grad_grad)

    
# def backward_tensor(self, grad_grad):
#     ph, pw = self.padding

#     grad_padded = np.pad(
#         grad_grad.data,
#         (
#             (0, 0),
#             (0, 0),
#             (ph, ph),
#             (pw, pw),
#         ),
#         mode="constant",
#     )

#     return _MaxPoolGather(
#         self.indices,
#         self.kernel_size,
#         self.stride,
#         self.padded_shape,
#         self.padding,
#         self.input_hw,
#     )(grad_padded)



class MaxPool2dFunction(Function):

    def __init__(self, kernel_size, stride=None, padding=0):
        self.kernel_size = _pair(kernel_size, "kernel_size")
        self.stride = (
            self.kernel_size
            if stride is None
            else _pair(stride, "stride")
        )
        self.padding = _pair(padding, "padding")

        if any(v <= 0 for v in self.kernel_size):
            raise ValueError("kernel_size values must be positive.")

        if any(v <= 0 for v in self.stride):
            raise ValueError("stride values must be positive.")

        if any(v < 0 for v in self.padding):
            raise ValueError("padding values cannot be negative.")

    def forward(self, x):
        if x.ndim != 4:
            raise ValueError(
                "MaxPool2d expects input shape (N, C, H, W)."
            )

        n, channels, height, width = x.shape
        kh, kw = self.kernel_size
        sh, sw = self.stride
        ph, pw = self.padding

        padded = np.pad(
            x,
            (
                (0, 0),
                (0, 0),
                (ph, ph),
                (pw, pw),
            ),
            mode="constant",
            constant_values=-np.inf,
        )

        padded_h, padded_w = padded.shape[2:]

        out_h = (padded_h - kh) // sh + 1
        out_w = (padded_w - kw) // sw + 1

        if out_h <= 0 or out_w <= 0:
            raise ValueError("Kernel size is too large for the input.")

        output = np.empty(
            (n, channels, out_h, out_w),
            dtype=np.float64,
        )

        self.argmax_indices = np.empty(
            (n, channels, out_h, out_w),
            dtype=np.int64,
        )

        self.input_shape = x.shape
        self.padded_shape = padded.shape

        for oy in range(out_h):
            for ox in range(out_w):
                start_y = oy * sh
                start_x = ox * sw

                window = padded[
                    :,
                    :,
                    start_y:start_y + kh,
                    start_x:start_x + kw,
                ]

                flattened = window.reshape(n, channels, kh * kw)

                indices = np.argmax(flattened, axis=2)

                output[:, :, oy, ox] = np.max(
                    flattened,
                    axis=2,
                )

                self.argmax_indices[:, :, oy, ox] = indices

        return output

        
    def backward(self, grad_output):
        return _scatter_maxpool_gradient(
            grad_output,
            self.argmax_indices,
            self.input_shape,
            self.kernel_size,
            self.stride,
            self.padding,
        )

    def backward_tensor(self, grad_output):
        return _MaxPoolScatter(
            self.argmax_indices,
            self.input_shape,
            self.kernel_size,
            self.stride,
            self.padding,
        )(grad_output)



class MaxPool2d(Module):

    def __init__(self, kernel_size, stride=None, padding=0):
        super().__init__()

        self.kernel_size = _pair(kernel_size, "kernel_size")
        self.stride = stride
        self.padding = _pair(padding, "padding")

        # Validate stride and kernel size through the Function constructor.
        MaxPool2dFunction(
            self.kernel_size,
            self.stride,
            self.padding,
        )

    def forward(self, x):
        return MaxPool2dFunction(
            self.kernel_size,
            self.stride,
            self.padding,
        )(x)

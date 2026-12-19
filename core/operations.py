
import numpy as np

from core.function import Function
from core.utils import sum_to_shape
from core.tensor import Tensor


class Add(Function):
    def forward(self, x, y):
        return x + y

    def backward(self, grad_output):
        x, y = self.inputs
        return (
            sum_to_shape(grad_output, x.data.shape),
            sum_to_shape(grad_output, y.data.shape)
        )

    def backward_tensor(self, grad_output):
        x, y = self.inputs
        return (
            _sum_to_shape_tensor(grad_output, x.shape),
            _sum_to_shape_tensor(grad_output, y.shape)
        )


class Sub(Function):
    def forward(self, x, y):
        return x - y

    def backward(self, grad_output):
        x, y = self.inputs
        return (
            sum_to_shape(grad_output, x.data.shape),
            sum_to_shape(-grad_output, y.data.shape)
        )

    def backward_tensor(self, grad_output):
        x, y = self.inputs
        return (
            _sum_to_shape_tensor(grad_output, x.shape),
            _sum_to_shape_tensor(-grad_output, y.shape)
        )


class Mul(Function):
    def forward(self, x, y):
        return x * y

    def backward(self, grad_output):
        x, y = self.inputs

        grad_x = grad_output * y.data
        grad_y = grad_output * x.data

        return (
            sum_to_shape(grad_x, x.data.shape),
            sum_to_shape(grad_y, y.data.shape)
        )

    def backward_tensor(self, grad_output):
        x, y = self.inputs

        grad_x = grad_output * y
        grad_y = grad_output * x

        return (
            _sum_to_shape_tensor(grad_x, x.shape),
            _sum_to_shape_tensor(grad_y, y.shape)
        )


class Pow(Function):
    def forward(self, x, power):
        return np.power(x, power)

    def backward(self, grad_output):
        x, power = self.inputs

        grad_x = grad_output * power.data * np.power(x.data, power.data - 1)

        if power.requires_grad:
            grad_power = (
                grad_output
                * self.output().data
                * np.log(x.data)
            )
            grad_power = sum_to_shape(grad_power, power.data.shape)
        else:
            grad_power = None

        return (
            sum_to_shape(grad_x, x.data.shape),
            grad_power
        )

    def backward_tensor(self, grad_output):
        x, power = self.inputs

        one = Tensor(1.0, requires_grad=False)

        grad_x = (
            grad_output
            * power
            * (x ** (power - one))
        )

        if power.requires_grad:
            from core.operations import Log

            grad_power = (
                grad_output
                * self.output()
                * Log.apply(x)
            )
            grad_power = _sum_to_shape_tensor(
                grad_power,
                power.shape
            )
        else:
            grad_power = None

        return (
            _sum_to_shape_tensor(grad_x, x.shape),
            grad_power
        )


class Neg(Function):
    def forward(self, x):
        return -x

    def backward(self, grad_output):
        return -grad_output

    def backward_tensor(self, grad_output):
        return -grad_output


class Sum(Function):
    def forward(self, x):
        return np.sum(x)

    def backward(self, grad_output):
        x, = self.inputs
        return np.ones_like(x.data) * grad_output

    def backward_tensor(self, grad_output):
        x, = self.inputs

        ones = Tensor(
            np.ones_like(x.data),
            requires_grad=False
        )

        return ones * grad_output


class Log(Function):
    def forward(self, x):
        return np.log(x)

    def backward(self, grad_output):
        x, = self.inputs
        return grad_output / x.data

    def backward_tensor(self, grad_output):
        x, = self.inputs
        return grad_output * (x ** -1)


def _sum_to_shape_tensor(tensor, target_shape):
    """
    Reduce a Tensor gradient to the shape of the original input.
    The reduction itself remains part of the computational graph.
    """
    target_shape = tuple(target_shape)

    if tensor.shape == target_shape:
        return tensor

    grad_shape = tensor.shape

    if len(grad_shape) < len(target_shape):
        raise ValueError(
            f"Cannot reduce shape {grad_shape} to {target_shape}"
        )

    padded_target = (
        (1,) * (len(grad_shape) - len(target_shape))
        + target_shape
    )

    axes = []

    for axis, (grad_dim, target_dim) in enumerate(
        zip(grad_shape, padded_target)
    ):
        if target_dim == grad_dim:
            continue

        if target_dim == 1:
            axes.append(axis)
        else:
            raise ValueError(
                f"Incompatible shapes: {grad_shape} and {target_shape}"
            )

    result = tensor

    for axis in reversed(axes):
        result = _sum_axis(result, axis)

    if result.shape != target_shape:
        result = _reshape_tensor(result, target_shape)

    return result


def _sum_axis(tensor, axis):
    return SumAxis.apply(
        tensor,
        Tensor(axis, requires_grad=False)
    )


def _reshape_tensor(tensor, target_shape):
    shape_tensor = Tensor(
        target_shape,
        requires_grad=False
    )
    return Reshape.apply(tensor, shape_tensor)


class SumAxis(Function):
    def forward(self, x, axis):
        self.axis = int(axis.item())
        return np.sum(x, axis=self.axis, keepdims=True)

    def backward(self, grad_output):
        x, axis = self.inputs
        return (
            np.broadcast_to(grad_output, x.data.shape).copy(),
            None
        )

    def backward_tensor(self, grad_output):
        x, axis = self.inputs

        shape_tensor = Tensor(
            x.shape,
            requires_grad=False
        )

        return (
            BroadcastTo.apply(grad_output, shape_tensor),
            None
        )


class Reshape(Function):
    def forward(self, x, shape):
        self.original_shape = x.shape
        target_shape = tuple(int(dim) for dim in shape.tolist())
        return np.reshape(x, target_shape)

    def backward(self, grad_output):
        return (
            np.reshape(grad_output, self.original_shape),
            None
        )

    def backward_tensor(self, grad_output):
        shape_tensor = Tensor(
            self.original_shape,
            requires_grad=False
        )

        return (
            Reshape.apply(grad_output, shape_tensor),
            None
        )


class BroadcastTo(Function):
    def forward(self, x, shape):
        target_shape = tuple(int(dim) for dim in shape.tolist())
        self.original_shape = x.shape
        return np.broadcast_to(x, target_shape).copy()

    def backward(self, grad_output):
        return (
            sum_to_shape(grad_output, self.original_shape),
            None
        )

    def backward_tensor(self, grad_output):
        return (
            _sum_to_shape_tensor(
                grad_output,
                self.original_shape
            ),
            None
        )

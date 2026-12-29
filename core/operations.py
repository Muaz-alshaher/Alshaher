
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
    def __init__(self, axis):
        self.axis = axis

    def forward(self, x):
        return np.sum(
            x,
            axis=self.axis,
            keepdims=True
        )

    def backward(self, grad_output):
        x = self.inputs[0].data

        return np.broadcast_to(
            grad_output,
            x.shape
        ).copy()

    def backward_tensor(self, grad_output):
        x = self.inputs[0]

        shape_tensor = Tensor(
            x.shape,
            requires_grad=False
        )

        return BroadcastTo.apply(
            grad_output,
            shape_tensor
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


class MatMul(Function):
    """
    Matrix multiplication with support for batched inputs
    and batch broadcasting.

    Both inputs must have at least 2 dimensions.
    """

    def forward(self, x, y):
        if x.ndim < 2 or y.ndim < 2:
            raise ValueError(
                "MatMul expects inputs with at least 2 dimensions."
            )

        if x.shape[-1] != y.shape[-2]:
            raise ValueError(
                f"Incompatible shapes for MatMul: {x.shape} and {y.shape}"
            )

        return np.matmul(x, y)

    def backward(self, grad_output):
        x, y = self.inputs

        grad_x = np.matmul(
            grad_output,
            np.swapaxes(y.data, -1, -2)
        )

        grad_y = np.matmul(
            np.swapaxes(x.data, -1, -2),
            grad_output
        )

        # Handle batch broadcasting.
        grad_x = sum_to_shape(grad_x, x.shape)
        grad_y = sum_to_shape(grad_y, y.shape)

        return grad_x, grad_y

    def backward_tensor(self, grad_output):
        x, y = self.inputs

        grad_x = MatMul.apply(
            grad_output,
            Transpose.apply(y)
        )

        grad_y = MatMul.apply(
            Transpose.apply(x),
            grad_output
        )

        # Keep broadcasting reductions in the computational graph.
        grad_x = _sum_to_shape_tensor(grad_x, x.shape)
        grad_y = _sum_to_shape_tensor(grad_y, y.shape)

        return grad_x, grad_y


class Transpose(Function):
    """
    Swap the last two dimensions of a Tensor.
    """

    def forward(self, x):
        if x.ndim < 2:
            raise ValueError(
                "Transpose expects a Tensor with at least 2 dimensions."
            )

        return np.swapaxes(x, -1, -2)

    def backward(self, grad_output):
        return np.swapaxes(grad_output, -1, -2)

    def backward_tensor(self, grad_output):
        return Transpose.apply(grad_output)


class ReLUFunction(Function):
    """
    ReLU activation function.

    forward:
        y = max(0, x)

    backward:
        dx = grad_output * (x > 0)
    """

    def forward(self, x):
        return np.maximum(0, x)

    def backward(self, grad_output):
        x = self.inputs[0].data

        mask = (x > 0).astype(np.float64)

        return grad_output * mask

    def backward_tensor(self, grad_output):
        x = self.inputs[0].data

        mask = Tensor(
            (x > 0).astype(np.float64),
            requires_grad=False
        )

        return grad_output * mask


class Sigmoid(Function):
    """
    Sigmoid activation function.

    forward:
        y = 1 / (1 + exp(-x))

    backward:
        dx = grad_output * y * (1 - y)
    """

    def forward(self, x):
        # Numerically stable sigmoid implementation.
        output = np.empty_like(x, dtype=np.float64)

        positive_mask = x >= 0
        negative_mask = ~positive_mask

        output[positive_mask] = (
            1.0 / (1.0 + np.exp(-x[positive_mask]))
        )

        exp_x = np.exp(x[negative_mask])

        output[negative_mask] = (
            exp_x / (1.0 + exp_x)
        )

        return output

    def backward(self, grad_output):
        y = self.output().data

        return grad_output * y * (1.0 - y)

    def backward_tensor(self, grad_output):
        y = self.output()

        return grad_output * y * (Tensor(1.0) - y)


class Tanh(Function):
    """
    Hyperbolic tangent activation function.

    forward:
        y = tanh(x)

    backward:
        dx = grad_output * (1 - y ** 2)
    """

    def forward(self, x):
        return np.tanh(x)

    def backward(self, grad_output):
        y = self.output().data

        return grad_output * (1.0 - y ** 2)

    def backward_tensor(self, grad_output):
        y = self.output()

        return grad_output * (1.0 - y ** 2)


class Softmax(Function):
    """
    Softmax activation function.

    The default axis is the last dimension.

    forward:
        y = exp(x - max(x)) / sum(exp(x - max(x)))

    backward:
        dx = y * (grad_output - sum(grad_output * y))
    """

    def __init__(self, axis=-1):
        self.axis = axis

    def forward(self, x):
        if x.ndim == 0:
            raise ValueError("Softmax expects a Tensor with at least 1 dimension.")

        if not isinstance(self.axis, int):
            raise TypeError("axis must be an integer.")

        axis = self.axis

        if axis < 0:
            axis += x.ndim

        if axis < 0 or axis >= x.ndim:
            raise ValueError(
                f"Invalid axis {self.axis} for input with {x.ndim} dimensions."
            )

        self.axis = axis

        # Numerical stability: subtract the maximum value.
        shifted_x = x - np.max(x, axis=axis, keepdims=True)

        exp_x = np.exp(shifted_x)

        return exp_x / np.sum(exp_x, axis=axis, keepdims=True)

    def backward(self, grad_output):
        y = self.output().data

        dot = np.sum(
            grad_output * y,
            axis=self.axis,
            keepdims=True
        )

        return y * (grad_output - dot)

    def backward_tensor(self, grad_output):
        y = self.output()

        dot = SumAxis(axis=self.axis)(
            grad_output * y
        )

        return y * (grad_output - dot)


class MSELoss(Function):
    """
    Mean Squared Error Loss.

    reduction:
        mean: average over all elements
        sum: sum over all elements
        none: return element-wise losses
    """

    def __init__(self, reduction="mean"):
        if reduction not in ("mean", "sum", "none"):
            raise ValueError(
                "reduction must be 'mean', 'sum', or 'none'."
            )

        self.reduction = reduction

    def forward(self, prediction, target):
        if prediction.shape != target.shape:
            raise ValueError(
                f"Prediction shape {prediction.shape} "
                f"must match target shape {target.shape}."
            )

        self.num_elements = prediction.size

        squared_error = (prediction - target) ** 2

        if self.reduction == "mean":
            return np.mean(squared_error)

        if self.reduction == "sum":
            return np.sum(squared_error)

        return squared_error

    def backward(self, grad_output):
        prediction, target = self.inputs

        factor = 2.0

        if self.reduction == "mean":
            factor /= self.num_elements

        grad_prediction = (
            factor
            * (prediction.data - target.data)
            * grad_output
        )

        grad_target = -grad_prediction

        return grad_prediction, grad_target

    def backward_tensor(self, grad_output):
        prediction, target = self.inputs

        factor = 2.0

        if self.reduction == "mean":
            factor /= self.num_elements

        grad_prediction = (
            (prediction - target)
            * factor
            * grad_output
        )

        grad_target = -grad_prediction

        return grad_prediction, grad_target


class CrossEntropyLoss(Function):
    """
    Cross Entropy Loss for classification.

    Inputs:
        logits: Tensor of shape (batch_size, num_classes)
        target:
            - Class indices: (batch_size,)
            - One-hot labels: (batch_size, num_classes)

    reduction:
        mean, sum, or none
    """

    def __init__(self, reduction="mean"):
        if reduction not in ("mean", "sum", "none"):
            raise ValueError(
                "reduction must be 'mean', 'sum', or 'none'."
            )

        self.reduction = reduction

    def forward(self, logits, target):
        if logits.ndim != 2:
            raise ValueError(
                "CrossEntropyLoss expects 2D logits: "
                "(batch_size, num_classes)."
            )

        batch_size, num_classes = logits.shape

        if batch_size == 0 or num_classes == 0:
            raise ValueError("Logits must not have empty dimensions.")

        # Convert class indices to one-hot representation.
        if target.shape == (batch_size,):
            if not np.all(np.isfinite(target)):
                raise ValueError("Target indices must be finite.")

            if not np.all(target == np.floor(target)):
                raise ValueError("Target indices must be integers.")

            indices = target.astype(np.int64)

            if np.any(indices < 0) or np.any(indices >= num_classes):
                raise ValueError("Target class index is out of range.")

            self.target_one_hot = np.zeros_like(
                logits,
                dtype=np.float64
            )

            self.target_one_hot[
                np.arange(batch_size),
                indices
            ] = 1.0

        elif target.shape == logits.shape:
            self.target_one_hot = target.astype(np.float64)

            if not np.all(np.isfinite(self.target_one_hot)):
                raise ValueError("One-hot targets must be finite.")

            if np.any(self.target_one_hot < 0):
                raise ValueError("Target values must be non-negative.")

            if not np.allclose(
                self.target_one_hot.sum(axis=1),
                1.0
            ):
                raise ValueError(
                    "Each one-hot target row must sum to 1."
                )

        else:
            raise ValueError(
                "Target must have shape (batch_size,) "
                "or the same shape as logits."
            )

        # Stable log-sum-exp calculation.
        max_logits = np.max(logits, axis=1, keepdims=True)

        shifted_logits = logits - max_logits

        log_sum_exp = (
            np.log(np.sum(np.exp(shifted_logits), axis=1))
            + max_logits.reshape(batch_size)
        )

        target_logits = np.sum(
            self.target_one_hot * logits,
            axis=1
        )

        losses = log_sum_exp - target_logits

        if self.reduction == "mean":
            return np.mean(losses)

        if self.reduction == "sum":
            return np.sum(losses)

        return losses

    def backward(self, grad_output):
        logits, target = self.inputs

        # Stable Softmax.
        shifted = logits.data - np.max(
            logits.data,
            axis=1,
            keepdims=True
        )

        exp_logits = np.exp(shifted)

        probabilities = (
            exp_logits
            / np.sum(exp_logits, axis=1, keepdims=True)
        )

        grad_logits = probabilities - self.target_one_hot

        if self.reduction == "mean":
            grad_logits /= logits.shape[0]

        if self.reduction == "none":
            grad_logits *= np.asarray(grad_output).reshape(-1, 1)
        else:
            grad_logits *= grad_output

        # Class labels are treated as non-differentiable targets.
        grad_target = np.zeros_like(target.data)

        return grad_logits, grad_target

    def backward_tensor(self, grad_output):
        logits, target = self.inputs

        probabilities = Softmax(axis=1)(logits)

        target_tensor = Tensor(
            self.target_one_hot,
            requires_grad=False
        )

        grad_logits = probabilities - target_tensor

        if self.reduction == "mean":
            grad_logits = grad_logits * (1.0 / logits.shape[0])

        elif self.reduction == "none":
            raise NotImplementedError(
                "CrossEntropyLoss with reduction='none' "
                "does not support create_graph=True yet."
            )

        grad_logits = grad_logits * grad_output

        grad_target = Tensor(
            np.zeros_like(target.data),
            requires_grad=False
        )

        return grad_logits, grad_target

    
class SelectTime(Function):
    """
    Select one timestep from a 3D Tensor.

    Input:
        x: (batch_size, sequence_length, features)
        index: scalar Tensor

    Output:
        (batch_size, features)
    """

    def forward(self, x, index):
        if x.ndim != 3:
            raise ValueError(
                "SelectTime expects a 3D Tensor."
            )

        if np.asarray(index).size != 1:
            raise ValueError("index must be a scalar.")

        self.index = int(np.asarray(index).item())
        self.input_shape = x.shape

        if not 0 <= self.index < x.shape[1]:
            raise IndexError("Timestep index out of range.")

        return x[:, self.index, :]

    def backward(self, grad_output):
        grad_x = np.zeros(
            self.input_shape,
            dtype=np.float64
        )

        grad_x[:, self.index, :] = grad_output

        return grad_x, None

    def backward_tensor(self, grad_output):
        index = Tensor(
            self.index,
            requires_grad=False
        )

        shape = Tensor(
            self.input_shape,
            requires_grad=False
        )

        grad_x = InsertTime.apply(
            grad_output,
            index,
            shape
        )

        return grad_x, None


class InsertTime(Function):
    """
    Insert a 2D Tensor gradient at one timestep
    inside a 3D zero Tensor.

    Input:
        x: (batch_size, features)
        index: scalar Tensor
        shape: target 3D shape

    Output:
        (batch_size, sequence_length, features)
    """

    def forward(self, x, index, shape):
        self.index = int(np.asarray(index).item())
        self.output_shape = tuple(
            int(dim) for dim in shape.tolist()
        )

        if len(self.output_shape) != 3:
            raise ValueError(
                "InsertTime expects a 3D target shape."
            )

        if x.ndim != 2:
            raise ValueError(
                "InsertTime expects a 2D input Tensor."
            )

        if not 0 <= self.index < self.output_shape[1]:
            raise IndexError("Timestep index out of range.")

        expected_shape = (
            self.output_shape[0],
            self.output_shape[2]
        )

        if x.shape != expected_shape:
            raise ValueError(
                f"Expected input shape {expected_shape}, "
                f"got {x.shape}."
            )

        output = np.zeros(
            self.output_shape,
            dtype=np.float64
        )

        output[:, self.index, :] = x

        return output

    def backward(self, grad_output):
        grad_x = grad_output[:, self.index, :]

        return grad_x, None, None

    def backward_tensor(self, grad_output):
        index = Tensor(
            self.index,
            requires_grad=False
        )

        grad_x = SelectTime.apply(
            grad_output,
            index
        )

        return grad_x, None, None
class StackTime(Function):
    """
    Stack timestep outputs along sequence dimension.

    Inputs:
        Multiple 2D Tensors of shape (batch_size, features)

    Output:
        (batch_size, sequence_length, features)
    """

    def forward(self, *inputs):
        if not inputs:
            raise ValueError(
                "StackTime requires at least one Tensor."
            )

        expected_shape = inputs[0].shape

        if len(expected_shape) != 2:
            raise ValueError(
                "Each timestep output must be a 2D Tensor."
            )

        for array in inputs:
            if array.shape != expected_shape:
                raise ValueError(
                    "All timestep Tensors must have "
                    "the same shape."
                )

        self.num_steps = len(inputs)

        return np.stack(inputs, axis=1)

    def backward(self, grad_output):
        return tuple(
            np.take(
                grad_output,
                index,
                axis=1
            )
            for index in range(self.num_steps)
        )

    def backward_tensor(self, grad_output):
        return tuple(
            SelectTime.apply(
                grad_output,
                Tensor(index, requires_grad=False)
            )
            for index in range(self.num_steps)
        )
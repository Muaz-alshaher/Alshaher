
import numpy as np


def sum_to_shape(grad, target_shape):
    """
    Reduce a broadcasted gradient to the original input shape.
    """

    grad = np.asarray(grad, dtype=np.float64)

    # Convert target shape to tuple
    target_shape = tuple(target_shape)

    # If shapes already match
    if grad.shape == target_shape:
        return grad

    # Gradient cannot have fewer dimensions than target
    if grad.ndim < len(target_shape):
        raise ValueError(
            f"Cannot reduce gradient shape {grad.shape} "
            f"to target shape {target_shape}"
        )

    # 1. Remove extra leading dimensions
    while grad.ndim > len(target_shape):
        grad = grad.sum(axis=0)

    # 2. Reduce dimensions that were broadcast from size 1
    for axis, (grad_dim, target_dim) in enumerate(
        zip(grad.shape, target_shape)
    ):

        if target_dim == 1 and grad_dim != 1:
            grad = grad.sum(axis=axis, keepdims=True)

        elif target_dim != grad_dim:
            raise ValueError(
                f"Incompatible shapes: {grad.shape} "
                f"and {target_shape}"
            )

    return grad.reshape(target_shape)

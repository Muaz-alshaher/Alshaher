
import numpy as np

from core.utils import sum_to_shape


def test_reduce_extra_dimension():

    grad = np.ones((2, 3))

    result = sum_to_shape(grad, (3,))

    assert np.array_equal(
        result,
        np.array([2, 2, 2])
    )


def test_reduce_broadcast_dimension():

    grad = np.ones((2, 3))

    result = sum_to_shape(grad, (1, 3))

    assert np.array_equal(
        result,
        np.array([[2, 2, 2]])
    )


def test_reduce_multiple_dimensions():

    grad = np.ones((2, 4, 3))

    result = sum_to_shape(grad, (1, 4, 1))

    assert np.array_equal(
        result,
        np.full((1, 4, 1), 6.0)
    )

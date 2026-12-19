
import numpy as np

from core.tensor import Tensor


def test_add_broadcasting():

    x = Tensor([
        [1, 2, 3],
        [4, 5, 6]
    ])

    y = Tensor([10, 20, 30])

    z = x + y

    expected = np.array([
        [11, 22, 33],
        [14, 25, 36]
    ])

    assert np.array_equal(z.data, expected)
    assert z.shape == (2, 3)

    loss = z.sum()
    loss.backward()
    

    assert x.grad.shape == (2, 3)
    assert y.grad.shape == (3,)

    assert np.array_equal(
        x.grad,
        np.ones((2, 3))
    )

    assert np.array_equal(
        y.grad,
        np.array([2, 2, 2])
    )


def test_mul_broadcasting():

    x = Tensor([
        [1, 2, 3],
        [4, 5, 6]
    ])

    y = Tensor([10, 20, 30])

    z = x * y

    assert z.shape == (2, 3)

    loss = z.sum()
    loss.backward()

    expected_x_grad = np.array([
        [10, 20, 30],
        [10, 20, 30]
    ])

    expected_y_grad = np.array([
        5, 7, 9
    ])

    assert np.array_equal(
        x.grad, expected_x_grad
    )

    assert np.array_equal(
        y.grad, expected_y_grad
    )

def test_multiple_dimension_broadcasting():

    x = Tensor(np.ones((2, 1, 3)))

    y = Tensor(np.ones((1, 4, 1)))

    z = x + y

    assert z.shape == (2, 4, 3)

    loss = z.sum()
    loss.backward()
    assert x.grad.shape == (2, 1, 3)
    assert y.grad.shape == (1, 4, 1)

    assert np.array_equal(
        x.grad,
        np.full((2, 1, 3), 4.0)
    )

    assert np.array_equal(
        y.grad,
        np.full((1, 4, 1), 6.0)
    )

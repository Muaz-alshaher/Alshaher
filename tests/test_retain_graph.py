
# import numpy as np
# import pytest

# from core.tensor import Tensor


# def test_retain_graph():

#     x = Tensor(2.0)

#     y = x ** 2

#     y.backward(retain_graph=True)

#     assert np.isclose(x.grad, 4.0)

#     # Reuse the same graph
#     y.backward(retain_graph=True)

#     assert np.isclose(x.grad, 8.0)

# def test_release_graph():

#     x = Tensor(2.0)

#     y = x ** 2

#     y.backward(retain_graph=False)

#     assert np.isclose(x.grad, 4.0)

#     with pytest.raises(RuntimeError):
#         y.backward()

# def test_retain_then_release():

#     x = Tensor(3.0)

#     y = x ** 2

#     y.backward(retain_graph=True)

#     assert np.isclose(x.grad, 6.0)

#     # Second call: release graph
#     y.backward(retain_graph=False)

#     assert np.isclose(x.grad, 12.0)

#     # Third call should fail
#     with pytest.raises(RuntimeError):
#         y.backward()

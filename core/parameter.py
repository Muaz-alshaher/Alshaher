from core.tensor import Tensor


class Parameter(Tensor):
    def __init__(self, data, requires_grad=True):
        if isinstance(data, Tensor):
            data = data.data

        super().__init__(
            data=data,
            requires_grad=requires_grad
        )
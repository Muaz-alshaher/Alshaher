import weakref
import numpy as np 
from core.tensor import Tensor
from core.grad_mode import is_grad_enabled
class Function :

    def __call__(self, *inputs):
        if not all(isinstance(x,Tensor) for x in inputs):
            raise TypeError("All inputs must be Tensor object")

        self.inputs=tuple(inputs)

        input_data = tuple(x.data for x in inputs)

        output_data = self.forward(*input_data)
        output_data = np.asarray(output_data, dtype=np.float64)

        requires_grad = (
            is_grad_enabled()
            and any(x.requires_grad for x in inputs)
        )
        output = Tensor(
            data=output_data,
            requires_grad=requires_grad,
            creator=self if requires_grad else None
        )
        self.output = weakref.ref(output)
        self.graph_freed = False
        return output

    @classmethod
    def apply(cls, *inputs):
        function = cls()
        return function(*inputs)

    def forward(self, *inputs):
        raise NotImplementedError

    def backward(self, grad_output):
        """Backward pass using NumPy arrays."""
        raise NotImplementedError

    def backward_tensor(self, grad_output):
        """
        Backward pass that builds a new computational graph.
        Subclasses must implement this for higher-order gradients.
        """
        raise NotImplementedError(
            f"{self.__class__.__name__} does not support create_graph=True."
        )

import numpy as np

class Tensor:

    def __init__(self,data,requires_grad=True, creator=None):
        self.data = np.asarray(data , dtype=np.float64)
        self.requires_grad = requires_grad
        self.grad = None
        self.creator = creator

    @property
    def shape(self):
        return self.data.shape

    @property
    def ndim(self):
        return self.data.ndim

    @property
    def size(self):
        return self.data.size

    
    def zero_grad(self):
        self.grad = None

    def __repr__(self):
        return (
            f"Tensor(data={self.data}, "
            f"grad={self.grad}, "
            f"requires_grad={self.requires_grad})"
        )

    @staticmethod
    def _ensure_tensor(value):
        if isinstance(value, Tensor):
            return value
        return Tensor(value, requires_grad=False)

    def __add__(self, other):
        from core.operations import Add

        other = self._ensure_tensor(other)
        return Add.apply(self, other)

    def __radd__(self, other):
        return self.__add__(other)

    def __sub__(self, other):
        from core.operations import Sub

        other = self._ensure_tensor(other)
        return Sub.apply(self, other)

    def __rsub__(self, other):
        other = self._ensure_tensor(other)
        return other.__sub__(self)

    def __mul__(self, other):
        from core.operations import Mul

        other = self._ensure_tensor(other)
        return Mul.apply(self, other)

    def __rmul__(self, other):
        return self.__mul__(other)

    def __pow__(self, power):
        from core.operations import Pow

        power = self._ensure_tensor(power)
        return Pow.apply(self, power)

    def __neg__(self):
        from core.operations import Neg

        return Neg.apply(self)

    def sum(self):
        from core.operations import Sum

        return Sum.apply(self)

    def _topological_sort(self):

        visited = set()
        topo_order = []

        def build_graph(tensor):

            if tensor in visited:
                return

            visited.add(tensor)

            function = tensor.creator

            if function is not None:

                if function.graph_freed:
                    raise RuntimeError(
                        "Computational graph has been freed. "
                        "Use retain_graph=True during backward "
                        "if you need to reuse it."
                    )

                for input_tensor in function.inputs:
                    build_graph(input_tensor)

            topo_order.append(tensor)

        build_graph(self)

        return topo_order


    
    def backward(self, retain_graph=False, create_graph=False):
        if not self.requires_grad:
            raise RuntimeError(
                "This Tensor does not require gradients."
            )

        if self.data.size != 1:
            raise RuntimeError(
                "backward() can only be called on scalar Tensors."
            )

        # Higher-order gradients require the original graph
        # to remain available.
        if create_graph:
            retain_graph = True

        topo_order = self._topological_sort()

        if create_graph:
            gradients = {
                self: Tensor(1.0, requires_grad=False)
            }
        else:
            gradients = {
                self: np.ones_like(self.data)
            }

        for tensor in reversed(topo_order):
            function = tensor.creator

            if function is None:
                continue

            grad_output = gradients.get(tensor)

            if grad_output is None:
                continue

            if create_graph:
                input_grads = function.backward_tensor(
                    grad_output
                )
            else:
                input_grads = function.backward(
                    grad_output
                )

            if not isinstance(input_grads, tuple):
                input_grads = (input_grads,)

            if len(input_grads) != len(function.inputs):
                raise RuntimeError(
                    "Incorrect number of gradients returned."
                )

            for input_tensor, input_grad in zip(
                function.inputs,
                input_grads
            ):
                if not input_tensor.requires_grad:
                    continue

                if input_grad is None:
                    continue

                if create_graph:
                    if not isinstance(input_grad, Tensor):
                        raise TypeError(
                            "backward_tensor() must return Tensor "
                            "gradients when create_graph=True."
                        )

                    if input_grad.shape != input_tensor.shape:
                        raise ValueError(
                            "Gradient shape does not match input shape."
                        )

                else:
                    input_grad = np.asarray(
                        input_grad,
                        dtype=np.float64
                    )

                    if input_grad.shape != input_tensor.data.shape:
                        raise ValueError(
                            "Gradient shape does not match input shape."
                        )

                # Accumulate gradients for shared inputs.
                if input_tensor in gradients:
                    gradients[input_tensor] = (
                        gradients[input_tensor] + input_grad
                    )
                else:
                    gradients[input_tensor] = input_grad

        # Accumulate into each Tensor.grad after the backward pass.
        for tensor, grad in gradients.items():
            if tensor.grad is None:
                tensor.grad = grad
            else:
                tensor.grad = tensor.grad + grad

        # Do not free the graph when create_graph=True.
        if not retain_graph:
            for tensor in topo_order:
                function = tensor.creator

                if function is not None:
                    function.inputs = ()
                    function.graph_freed = True

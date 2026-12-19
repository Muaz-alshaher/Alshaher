
import numpy as np

from core.tensor import Tensor


def test_simple_backward():

    x = Tensor(2.0)
    y = Tensor(3.0)

    z = x * y

    z.backward()

    assert z.grad == 1.0
    assert x.grad == 3.0
    assert y.grad == 2.0


def test_add_backward():

    x = Tensor(2.0)
    y = Tensor(3.0)

    z = x + y

    z.backward()

    assert x.grad == 1.0
    assert y.grad == 1.0


def test_sub_backward():

    x = Tensor(5.0)
    y = Tensor(3.0)

    z = x - y

    z.backward()

    assert x.grad == 1.0
    assert y.grad == -1.0


def test_pow_backward():

    x = Tensor(3.0)

    z = x ** 2

    z.backward()

    assert np.isclose(x.grad, 6.0)


def test_neg_backward():

    x = Tensor(5.0)

    z = -x

    z.backward()

    assert x.grad == -1.0

def test_gradient_accumulation():

    x = Tensor(2.0)
    y = Tensor(3.0)

    a = x * y
    b = a + x
    c = a * y

    z = b + c

    z.backward()

    # z = (x*y + x) + (x*y*y)
    #
    # dz/dx = y + 1 + y*y = 13
    # dz/dy = x + 2*x*y = 14

    assert np.isclose(z.data, 26.0)
    assert np.isclose(x.grad, 13.0)
    assert np.isclose(y.grad, 14.0)
# ```

# النتائج المتوقعة:

# <box border radius="lg" padding={3} gap={2}>
#   **النتائج الرياضية**
#   | Variable | Expected Gradient |
#   |---|---:|
#   | `x` | 13 |
#   | `y` | 14 |
#   | `z` | 1 |
#   <badge color="success">Gradient Accumulation Test</badge>
# </box>

## 7. تصحيح مهم في طريقة تراكم Gradient

# هناك تحسين ضروري قبل اعتماد `backward()` السابق.

# لا ينبغي استخدام `tensor.grad` مباشرة باعتباره Gradient الخاص بالمرور الحالي؛ لأنه قد يحتوي على مشتقات من استدعاء سابق لـ `backward()`.

# الحل الأفضل هو استخدام قاموس محلي اسمه `gradients` لتخزين مشتقات الاستدعاء الحالي، مع الاستمرار في تجميع النتائج داخل `.grad`.

# **استبدل دالة `backward()` السابقة بهذه النسخة:**

# <CodeBlock language="python" editable>
    def backward(self, retain_graph=False, create_graph=False):

        if not self.requires_grad:
            raise RuntimeError(
                "This Tensor does not require gradients."
            )

        if create_graph:
            raise NotImplementedError(
                "Higher-order gradients are not implemented yet."
            )

        if self.data.size != 1:
            raise RuntimeError(
                "backward() can only be called on scalar Tensors."
            )

        # 1. Build topological order
        topo_order = self._topological_sort()

        # 2. Store gradients for this backward call
        gradients = {
            self: np.ones_like(self.data)
        }

        # Accumulate the initial gradient
        if self.grad is None:
            self.grad = gradients[self].copy()
        else:
            self.grad += gradients[self]

        # 3. Traverse in reverse topological order
        for tensor in reversed(topo_order):

            function = tensor.creator

            if function is None:
                continue

            # Use only the gradient of this backward call
            grad_output = gradients[tensor]

            input_grads = function.backward(grad_output)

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

                input_grad = np.asarray(
                    input_grad,
                    dtype=np.float64
                )

                if input_grad.shape != input_tensor.data.shape:
                    raise ValueError(
                        "Gradient shape does not match input shape."
                    )

                # Accumulate within the current backward call
                if input_tensor in gradients:
                    gradients[input_tensor] += input_grad
                else:
                    gradients[input_tensor] = input_grad.copy()

                # Accumulate permanently in Tensor.grad
                if input_tensor.grad is None:
                    input_tensor.grad = input_grad.copy()
                else:
                    input_tensor.grad += input_grad

            # Release graph references
            if not retain_graph:
                function.inputs = ()

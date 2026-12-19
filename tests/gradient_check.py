
def numerical_gradient(func, x, eps=1e-5):

    x_plus = x + eps
    x_minus = x - eps

    f_plus = func(x_plus)
    f_minus = func(x_minus)

    return (f_plus - f_minus) / (2 * eps)

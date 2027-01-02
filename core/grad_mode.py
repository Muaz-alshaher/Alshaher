
from contextvars import ContextVar


_grad_enabled = ContextVar(
    "grad_enabled",
    default=True
)


def is_grad_enabled():
    """Return whether automatic gradient tracking is enabled."""
    return _grad_enabled.get()


class no_grad:
    """
    Context manager that temporarily disables gradient tracking.
    Supports nested contexts and restores the previous state.
    """

    def __init__(self):
        self._tokens = []

    def __enter__(self):
        token = _grad_enabled.set(False)
        self._tokens.append(token)
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        token = self._tokens.pop()
        _grad_enabled.reset(token)
        return False

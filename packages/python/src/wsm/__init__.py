"""Python tools for editing, evaluating, and saving model weights."""

from .configuration import open_model as open

__version__ = "0.1.0"
__all__ = ["Theta", "WeightModel", "execute_program", "open"]


def __getattr__(name):
    if name == "Theta":
        from .theta import Theta
        return Theta
    if name == "WeightModel":
        from .editing import WeightModel
        return WeightModel
    if name == "execute_program":
        from .program import execute_program
        return execute_program
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

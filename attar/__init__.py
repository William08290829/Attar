"""Attar: a fast loop for physical design. Designs from any source become GPU tensors (Design), metrics evaluate
them (Evaluator), and a basic set of tensorized engines (attar.algo) makes them move. What a design can do follows
from the facts it has. See README.md."""
__version__ = '1.2.0'

from .design import Design, load, zoo
from .io.distill import distill
from .eval.evaluator import Evaluator
from .hub import fetch

__all__ = ['Design', 'load', 'zoo', 'fetch', 'distill', 'Evaluator', '__version__']


def __getattr__(name):
    if name == 'algo':                      # loaded on first use (it imports every engine)
        import importlib
        return importlib.import_module('attar.algo')
    from ._alias import attribute           # the 1.1 names (attar.timing, ...): deprecated, removed in 1.3
    return attribute(name)

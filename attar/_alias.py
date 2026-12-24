"""Deprecated import paths (removed in 1.3): an old package name becomes the new package, and its submodules the new submodules
(the same module objects, so isinstance checks and monkeypatching keep working). Submodules are resolved on import, not
eagerly: some of them import triton."""
import importlib
import importlib.abc
import importlib.util
import sys
import warnings


class _Loader(importlib.abc.Loader):
    def __init__(self, target):
        self.target = target

    def create_module(self, spec):
        m = importlib.import_module(self.target)
        self.spec = m.__spec__
        return m

    def exec_module(self, module):
        module.__spec__ = self.spec         # (the import system put the old name's there)


class _Finder(importlib.abc.MetaPathFinder):
    def __init__(self):
        self.prefixes = {}

    def find_spec(self, fullname, path=None, target=None):
        for old, new in self.prefixes.items():
            if fullname.startswith(old + '.'):
                real = new + fullname[len(old):]
                if importlib.util.find_spec(real) is None:
                    return None
                return importlib.util.spec_from_loader(fullname, _Loader(real))
        return None


_FINDER = _Finder()
_NEW = {'naive': 'attar.algo', 'timing': 'attar.eval.timing', 'route': 'attar.eval.route', 'rules': 'attar.eval.rules',
        'evaluator': 'attar.eval.evaluator', 'metrics': 'attar.eval.metrics'}


def attribute(name):
    """attar.<name> without an import of it (attar.timing after `import attar`): warn, and the new module."""
    if name not in _NEW:
        raise AttributeError('module %r has no attribute %r' % ('attar', name))
    warnings.warn('attar.%s is deprecated; use %s (removed in 1.3)' % (name, _NEW[name]), DeprecationWarning, stacklevel=3)
    return importlib.import_module(_NEW[name])


def package(old, new):
    """Called from the old package's __init__: warn, and make `old` (and every `old.x`) the new package (and `new.x`)."""
    warnings.warn('%s is deprecated; use %s (removed in 1.3)' % (old, new), DeprecationWarning, stacklevel=3)
    if _FINDER not in sys.meta_path:
        sys.meta_path.insert(0, _FINDER)
    _FINDER.prefixes[old] = new
    sys.modules[old] = importlib.import_module(new)


def module(old, new):
    """Called from an old module file: warn, and make `old` the new module."""
    warnings.warn('%s is deprecated; use %s (removed in 1.3)' % (old, new), DeprecationWarning, stacklevel=3)
    sys.modules[old] = importlib.import_module(new)

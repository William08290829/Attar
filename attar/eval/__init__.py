"""Evaluation: Attar's measurements, ported from OpenSTA / OpenROAD (timing, DRV, power, routing, rules, metrics)."""
import importlib


def __getattr__(name):                      # the parts, loaded on first use
    if name in ('timing', 'route', 'rules', 'evaluator', 'metrics'):
        return importlib.import_module('attar.eval.' + name)
    raise AttributeError('module %r has no attribute %r' % (__name__, name))

"""attar.eval.timing.dmp on the CPU in C++ (attar/eval/timing/csrc/dmp.cpp over csrc/dmp_core.h): OpenSTA's dmp_ceff_elmore gate
and load delay, one element at a time in double precision, each iteration loop stopping when its element has converged
or failed, OpenMP over the elements; bit for bit the GPU's fused kernels (attar.eval.timing.dmp_triton, MODE 2), the
waveform state passed between the gate and its loads in float64 as there. The timer uses it on the CPU in place of the
PyTorch reference (attar.eval.timing.dmp); gate / load have their signatures. Built with g++ on first use (attar.cbuild);
available() is False when that fails (the timer then keeps the PyTorch path)."""
import ctypes
import os

import numpy as np
import torch

from ... import cbuild
from .dmp import FIND_ROOT_MAX_ITER, NEWTON_MAX_ITER

_DIR = os.path.join(os.path.dirname(__file__), 'csrc')
# no FMA contraction: the rounding of the Triton kernels (launched without it) and of OpenSTA on x86
FLAGS = ['-O3', '-std=c++17', '-fopenmp', '-ffp-contract=off', '-shared', '-fPIC']
NSTATE = 17


def compile_lib(name, src):
    """Build csrc/<src> (with the csrc headers) once per source version; returns the ctypes library. Raises when g++
    fails."""
    return cbuild.build(name, os.path.join(_DIR, src), FLAGS, include=_DIR)


def _setup(lib):
    P, I64, I = ctypes.c_void_p, ctypes.c_int64, ctypes.c_int
    lib.attar_dmp_gate.argtypes = [I64, P, P, P, P, I64, P, P, P, P, P, P, P, P, P, P, I, I, I]
    lib.attar_dmp_gate.restype = I
    lib.attar_dmp_load.argtypes = [I64, P, P, P, P, P, P, I, I]
    lib.attar_dmp_load.restype = I


_HELPER = cbuild.Helper('dmp', os.path.join(_DIR, 'dmp.cpp'), FLAGS, _setup, include=_DIR)
_build = _HELPER.lib
_threads = cbuild.threads
available, error = _HELPER.available, _HELPER.error


def _np(t, dt):
    return np.ascontiguousarray(t.detach().cpu().numpy(), dt)


def _ptr(a):
    return a.ctypes.data_as(ctypes.c_void_p)


class Tables:
    """The library tables as the C++ reads them (float32 / int64, contiguous), made once per timer."""

    def __init__(self, ix1, ix2, val, tn):
        self.ix1, self.ix2, self.val = _np(ix1, np.float32), _np(ix2, np.float32), _np(val, np.float32)
        self.tn = _np(tn, np.int64)
        self.K = int(self.ix1.shape[-1])


def gate(tables, lib, orf, slew, ctot, c_far, rpi, thr):
    """Same as attar.eval.timing.sta.arc_eval (tables: a Tables): (delay, driver slew, state (N, 17)); delay and slew
    float32, the state float64 (load reads it)."""
    N = len(lib)
    delay = np.empty(N, np.float32); dslew = np.empty(N, np.float32); state = np.empty((N, NSTATE), np.float64)
    if N:
        T = tables
        args = [_np(lib, np.int64), _np(orf, np.int64), _np(slew, np.float32), _np(ctot, np.float32),
                _np(c_far, np.float32), _np(rpi, np.float32), _np(thr, np.float32)]
        _build().attar_dmp_gate(N, _ptr(T.ix1), _ptr(T.ix2), _ptr(T.val), _ptr(T.tn), T.K, *[_ptr(a) for a in args],
                                _ptr(delay), _ptr(dslew), _ptr(state), NEWTON_MAX_ITER, FIND_ROOT_MAX_ITER, _threads())
    return torch.from_numpy(delay), torch.from_numpy(dslew), torch.from_numpy(state)


def load(state, elmore, rise, lthr):
    """Same as attar.eval.timing.sta.load_eval: (wire delay, load slew), float32 tensors."""
    N = len(elmore)
    w = np.empty(N, np.float32); s = np.empty(N, np.float32)
    if N:
        args = [_np(state, np.float64), _np(elmore, np.float32), _np(rise, np.uint8), _np(lthr, np.float32)]
        _build().attar_dmp_load(N, *[_ptr(a) for a in args], _ptr(w), _ptr(s), FIND_ROOT_MAX_ITER, _threads())
    return torch.from_numpy(w), torch.from_numpy(s)

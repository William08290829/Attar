"""Abacus legalization of one height class (attar/algo/csrc/abacus.cpp; algo.legalize(method='abacus')). The C++ is
built with g++ on first use (attar.cbuild)."""
import ctypes
import os

import numpy as np
import torch

from ..cbuild import Helper

_SRC = os.path.join(os.path.dirname(__file__), 'csrc', 'abacus.cpp')


def _setup(lib):
    P = ctypes.c_void_p
    lib.attar_abacus.argtypes = [ctypes.c_int, P, P, P, ctypes.c_int, P, P, ctypes.c_int, P, P, P, ctypes.c_double,
                                 P, P, P]
    lib.attar_abacus.restype = ctypes.c_int


_HELPER = Helper('abacus', _SRC, ['-O3', '-std=c++17', '-shared', '-fPIC'], _setup)
available, error = _HELPER.available, _HELPER.error


def solve_class(gx, gy, w, band_y, roff, seg_row, s0, s1, sw):
    """One height class on its bands (lg._solve_class's inputs): gx target x (global sites), gy target bottom y (um),
    w widths (sites); bands at band_y (ascending) with x origin roff (global sites); free segments (seg_row = band,
    [s0, s1) band sites). Returns (band, x in band sites, unfit) on gx's device."""
    lib = _HELPER.lib()
    if lib is None:
        raise RuntimeError("algo.legalize(method='abacus') needs g++: %s" % error())
    dev = gx.device
    c = lambda t, dt: np.ascontiguousarray(t.detach().cpu().numpy().astype(dt))  # noqa: E731
    gx_, gy_, w_ = c(gx, np.float64), c(gy, np.float64), c(w, np.float64)
    by, ro = c(band_y, np.float64), c(roff, np.float64)
    sr, a, b = c(seg_row, np.int64), c(s0, np.float64), c(s1, np.float64)
    n = len(gx_)
    band = np.zeros(n, np.int64); x = np.zeros(n, np.float64); unfit = np.zeros(n, np.uint8)
    p = lambda v: v.ctypes.data_as(ctypes.c_void_p)  # noqa: E731
    lib.attar_abacus(n, p(gx_), p(gy_), p(w_), len(by), p(by), p(ro), len(sr), p(sr), p(a), p(b), float(sw),
                     p(band), p(x), p(unfit))
    return (torch.as_tensor(band, device=dev), torch.as_tensor(x, device=dev),
            torch.as_tensor(unfit.astype(bool), device=dev))

"""Large nets of the timer's placement parasitics on the CPU: OpenROAD's estimate-parasitics tree for nets of any size
(pdr::primDijkstra: nearest-neighbor sweep, Prim-Dijkstra, steinerize) and the RC moments attar.eval.timing.sta.tree_elmore
computes on the GPU for nets up to 256 pins; the global router's trees (pd_edges). The C++ (attar/eval/timing/csrc/pdtree.cpp)
is built with g++ on first use (attar.cbuild); available() is False when that fails (the timer then lumps large
nets)."""
import ctypes
import os

import numpy as np

from ... import cbuild
from ...cbuild import Helper

_SRC = os.path.join(os.path.dirname(__file__), 'csrc', 'pdtree.cpp')


def _setup(lib):
    P = ctypes.c_void_p
    f = lib.attar_pd_rc
    f.argtypes = [ctypes.c_int, P, P, P, P, ctypes.c_int, P, P, ctypes.c_double, ctypes.c_double, ctypes.c_double,
                  ctypes.c_float, P, P, P, ctypes.c_int]
    f.restype = ctypes.c_int
    f = lib.attar_pd_edges
    f.argtypes = [ctypes.c_int, P, P, P, ctypes.c_float, P, P, P, ctypes.c_int, P, ctypes.c_int, P, P]
    f.restype = ctypes.c_int


_HELPER = Helper('pdtree', _SRC, ['-O3', '-std=c++17', '-fopenmp', '-shared', '-fPIC'], _setup)
available, error = _HELPER.available, _HELPER.error


def _lib():
    lib = _HELPER.lib()
    if lib is None:
        raise RuntimeError('attar.eval.timing.steiner_big unavailable: %s' % error())
    return lib


def pd_rc(x, y, ptr, drv, cap, rv, r, c, dbu, alpha=0.3, threads=None):
    """Per net (CSR ptr over pins): x, y pin locations in dbu (int), drv the driver's index within its net, cap (M, V)
    pin capacitances, rv (M,) the pins' via resistances; r, c wire RC per um. Returns (elm (M, V) Elmore delays at the
    pins, pi (E, V, 3) near C / R / far C, length (E,) um), as attar.eval.timing.sta.tree_elmore."""
    lib = _lib()
    x = np.ascontiguousarray(x, np.int32); y = np.ascontiguousarray(y, np.int32)
    ptr = np.ascontiguousarray(ptr, np.int64); drv = np.ascontiguousarray(drv, np.int64)
    cap = np.ascontiguousarray(cap, np.float32); rv = np.ascontiguousarray(rv, np.float32)
    E, M, V = len(ptr) - 1, len(x), cap.shape[1]
    elm = np.zeros((M, V), np.float32); pi = np.zeros((E, V, 3), np.float32); length = np.zeros(E, np.float32)
    p = lambda a: a.ctypes.data_as(ctypes.c_void_p)  # noqa: E731
    lib.attar_pd_rc(E, p(ptr), p(drv), p(x), p(y), V, p(cap), p(rv), float(r), float(c), float(dbu), float(alpha),
                    p(elm), p(pi), p(length), int(threads or cbuild.threads()))
    return elm, pi, length


def pd_edges(x, y, ptr, alpha=0.0, threads=None, drv=None, sort=True, check=False, palpha=None):
    """Per net (CSR ptr over points, x / y int): the edges of OpenROAD's Prim-Dijkstra tree over its points
    (steinerized; alpha 0: a rectilinear minimum spanning tree, steinerized), zero-length ones dropped, from the root
    outward (each edge's first point is nearer the root). drv: per net the root's index within the net (pd_rc's driver:
    with the same alpha, the same tree as pd_rc's); default its first point. sort: the points sorted by (x, y) first,
    as estimate-parasitics (and pd_rc) does; False keeps the given order, as global routing passes its pins (ties in
    the tree follow the order). check: also return per net whether stt's checkTree rejects its tree (OpenROAD then
    builds it with FLUTE instead). palpha: per point its own alpha instead (a point joins the tree at the weight
    length + palpha[point] x path length: e.g. critical sinks by short paths, the others as a spanning tree).
    Returns (edges (K, 4) int32 as x0, y0, x1, y1, net (K,) int64[, rejected (E,) bool])."""
    lib = _lib()
    x = np.ascontiguousarray(x, np.int32); y = np.ascontiguousarray(y, np.int32)
    ptr = np.ascontiguousarray(ptr, np.int64)
    E = len(ptr) - 1
    cnt = np.zeros(E, np.int64)
    p = lambda a: a.ctypes.data_as(ctypes.c_void_p)  # noqa: E731
    th = int(threads or cbuild.threads())
    dv = None if drv is None else np.ascontiguousarray(drv, np.int64)
    dp = None if dv is None else p(dv)
    chk = np.zeros(E, np.int8) if check else None
    pa = None if palpha is None else np.ascontiguousarray(palpha, np.float32)
    pp = None if pa is None else p(pa)
    lib.attar_pd_edges(E, p(ptr), p(x), p(y), float(alpha), p(cnt), None, None, th, dp, int(bool(sort)),
                       None if chk is None else p(chk), pp)
    off = np.concatenate([[0], np.cumsum(cnt)]).astype(np.int64)
    out = np.zeros((int(off[-1]), 4), np.int32)
    lib.attar_pd_edges(E, p(ptr), p(x), p(y), float(alpha), p(cnt), p(off), p(out), th, dp, int(bool(sort)), None, pp)
    enet = np.repeat(np.arange(E, dtype=np.int64), cnt)
    return (out, enet, chk.astype(bool)) if check else (out, enet)

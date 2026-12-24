"""NLDM tables and the delay calculation of one stage (gate and wire), the PyTorch reference of the timer's
kernels (attar.eval.timing.sta; DmpCeff in attar.eval.timing.dmp)."""
import math

import numpy as np
import torch


LN9 = math.log(9.0)


INF = float('inf')


def nldm(ix1, ix2, val, n, x, y):
    """Table lookup for E arcs: ix1, ix2 (E, K) axes, val (E, K, K), n (E, 2) sizes, x / y (E,) -> (E,).
    Bilinear inside, linear extrapolation outside (from the end segment), constant along a size-1 axis."""
    E, K = ix1.shape
    dev = x.device
    idx = []
    for ax, v, nn in ((ix1, x, n[:, 0].long()), (ix2, y, n[:, 1].long())):
        if K > 2:
            j = torch.arange(1, K - 1, device=dev)
            i0 = ((v[:, None] >= ax[:, 1:K - 1]) & (j[None] < nn[:, None] - 1)).sum(1)
        else:
            i0 = torch.zeros(E, dtype=torch.long, device=dev)
        i1 = torch.minimum(i0 + 1, (nn - 1).clamp(min=0))
        a0 = ax.gather(1, i0[:, None])[:, 0]; a1 = ax.gather(1, i1[:, None])[:, 0]
        den = a1 - a0
        t = torch.where((i1 > i0) & (den != 0), (v - a0) / torch.where(den != 0, den, torch.ones_like(den)), torch.zeros_like(v))
        idx.append((i0, i1, t))
    (i0, i1, tx), (j0, j1, ty) = idx
    flat = val.reshape(E, K * K)
    g = lambda i, j: flat.gather(1, (i * K + j)[:, None])[:, 0]
    return (g(i0, j0) * (1 - tx) * (1 - ty) + g(i1, j0) * tx * (1 - ty) + g(i0, j1) * (1 - tx) * ty + g(i1, j1) * tx * ty)


STATE = ('valid', 'k0', 'k1', 'k2', 'k3', 'k4', 'p1', 'p2', 't0', 'dt', 'vo_delay', 'ub', 'drvr_slew', 'vth', 'vl', 'vh',
         'derate')


def _stack_tables(a, b):
    """Two libraries' tables (A, 4, K...) one after the other, padded to the larger K (the sizes in t_n say how much
    of each table is real)."""
    if a.shape[2:] != b.shape[2:]:
        k = [max(x, y) for x, y in zip(a.shape[2:], b.shape[2:])]
        pad = lambda v: torch.nn.functional.pad(v, [p for i in reversed(range(len(k))) for p in (0, k[i] - v.shape[2 + i])])  # noqa: E731
        a, b = pad(a), pad(b)
    return torch.cat([a, b])


def arc_eval(ix1, ix2, val, tn, lib, orf, slew, ctot, c_far, rpi, thr, steps=None):
    """OpenSTA's dmp_ceff_elmore gate delay for a batch of cell arcs (attar.eval.timing.dmp.gate): gate delay, driver slew and the
    driver model each load's wire delay needs, packed as STATE columns. ctot: the driven net's total capacitance for
    this analysis (max or min pin caps), (c_far, rpi): its pi model's far capacitance and resistance (the near one is
    ctot - c_far). thr: the driver library's (output threshold, slew lower, slew upper, slew derate)."""
    from . import dmp
    F = torch.float64                                    # OpenSTA's precision (float32 fails on strongly resistive nets)
    dt_out = slew.dtype
    tab = (ix1[lib, orf].to(F), ix2[lib, orf].to(F), val[lib, orf].to(F), tn[lib, orf],
           ix1[lib, 2 + orf].to(F), ix2[lib, 2 + orf].to(F), val[lib, 2 + orf].to(F), tn[lib, 2 + orf])
    slew, ctot, c_far, rpi, thr = slew.to(F), ctot.to(F), c_far.to(F), rpi.to(F), thr.to(F)
    c_far = torch.minimum(c_far, ctot)
    delay, dslew, _, stt = dmp.gate(tab, slew, ctot, (ctot - c_far).clamp(min=0), rpi, c_far,
                                    thr[:, 0], thr[:, 1], thr[:, 2], thr[:, 3], steps or dmp.EAGER)
    # the state in float64, as the fused kernels keep it between an arc and its loads (the driver slew as returned)
    stt['drvr_slew'] = dslew.to(dt_out).to(F)
    return delay.to(dt_out), dslew.to(dt_out), torch.stack([stt[k].to(F) for k in STATE], 1)


def load_eval(state, elmore, rise, lthr, steps=None):
    """Wire delay and load slew of the loads of a batch of arcs (attar.eval.timing.dmp.load), at the loads' thresholds
    (DelayCalcBase::thresholdAdjust). state: the arcs' STATE rows, one per load; lthr: the loads' (input threshold,
    slew lower, slew upper, slew derate)."""
    from . import dmp
    F, dt_out = torch.float64, elmore.dtype
    st_ = {k: state[:, i].to(F) for i, k in enumerate(STATE)}
    st_['valid'] = st_['valid'] > 0.5
    w, sl = dmp.load(st_, elmore.to(F), steps or dmp.EAGER)
    lthr = lthr.to(F)
    w, sl = dmp.threshold_adjust(w, sl, rise, st_['vth'], st_['vl'], st_['vh'], st_['derate'],
                                 lthr[:, 0], lthr[:, 1], lthr[:, 2], lthr[:, 3])
    return w.to(dt_out), sl.to(dt_out)


def _default_thresholds(info):
    """(rise, fall) x (input, slew lower, slew upper, slew derate) of the first library read (ports, missing data)."""
    dt_ = info.get('default_thresholds') or {'input': (.5, .5), 'slew_lower': (.2, .2), 'slew_upper': (.8, .8),
                                              'slew_derate': 1.0}
    return np.array([[dt_['input'][i], dt_['slew_lower'][i], dt_['slew_upper'][i], dt_['slew_derate']] for i in (0, 1)],
                    np.float32)

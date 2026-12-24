"""attar.eval.timing.dmp as the GPU timer's fused per-level kernels (stage: stage_gate_kernel, then stage_load_kernel): one
thread lane per arc (gate) or per load (wire), every iteration in registers. The math is attar.eval.timing.dmp's, which
follows OpenSTA's DmpCeff.cc line by line; attar.eval.timing.dmp stays the PyTorch reference (tests). The delay model runs in float64 by default (OpenSTA's precision), arrivals in float32. The kernels
are compiled without FMA contraction (as OpenSTA on x86): the C++ of attar/eval/timing/csrc/dmp_core.h, line for line the same
math, then gives the same bits on the CPU (the CPU timer, the incremental re-timing).
"""
import torch
import triton
import triton.language as tl

from .dmp import FIND_ROOT_MAX_ITER, NEWTON_MAX_ITER

ROOT_N = FIND_ROOT_MAX_ITER
NSTATE = 17


@triton.jit
def _exp2(x):
    y = 1.0 + x / 4096.0
    for _ in tl.static_range(12):
        y = y * y
    return tl.where(x < -12.0, 0.0, y)


@triton.jit
def _k(v: tl.constexpr, like):
    """The constant v in like's precision: a float literal is a float32 constant in Triton, so float64 lanes would see
    float32(v), not OpenSTA's double constant."""
    return tl.full([], v, like.dtype)


@triton.jit
def _nldm(ix1, ix2, val, nn, base, x, y, mask, K):
    """attar.eval.timing.sta.nldm for one table per lane: base = (arc * 4 + slot); bilinear, linear extrapolation."""
    n1 = tl.load(nn + base * 2, mask=mask, other=1)
    n2 = tl.load(nn + base * 2 + 1, mask=mask, other=1)
    i0 = tl.zeros_like(n1)
    j0 = tl.zeros_like(n1)
    for j in range(1, K - 1):
        a = tl.load(ix1 + base * K + j, mask=mask, other=0.0)
        b = tl.load(ix2 + base * K + j, mask=mask, other=0.0)
        i0 += ((x >= a) & (j < n1 - 1)).to(tl.int32)
        j0 += ((y >= b) & (j < n2 - 1)).to(tl.int32)
    i1 = tl.minimum(i0 + 1, tl.maximum(n1 - 1, 0))
    j1 = tl.minimum(j0 + 1, tl.maximum(n2 - 1, 0))
    a0 = tl.load(ix1 + base * K + i0, mask=mask, other=0.0).to(x.dtype)
    a1 = tl.load(ix1 + base * K + i1, mask=mask, other=1.0).to(x.dtype)
    b0 = tl.load(ix2 + base * K + j0, mask=mask, other=0.0).to(y.dtype)
    b1 = tl.load(ix2 + base * K + j1, mask=mask, other=1.0).to(y.dtype)
    da = a1 - a0
    db = b1 - b0
    tx = tl.where((i1 > i0) & (da != 0), (x - a0) / tl.where(da != 0, da, 1.0), 0.0)
    ty = tl.where((j1 > j0) & (db != 0), (y - b0) / tl.where(db != 0, db, 1.0), 0.0)
    vb = val + base * K * K
    v00 = tl.load(vb + i0 * K + j0, mask=mask, other=0.0); v10 = tl.load(vb + i1 * K + j0, mask=mask, other=0.0)
    v01 = tl.load(vb + i0 * K + j1, mask=mask, other=0.0); v11 = tl.load(vb + i1 * K + j1, mask=mask, other=0.0)
    return v00 * (1 - tx) * (1 - ty) + v10 * tx * (1 - ty) + v01 * (1 - tx) * ty + v11 * tx * ty


@triton.jit
def _y0(t, cl, rd):
    return t - rd * cl * (1.0 - _exp2(-t / (rd * cl)))


@triton.jit
def _y0dt(t, cl, rd):
    return 1.0 - _exp2(-t / (rd * cl))


@triton.jit
def _y0dcl(t, cl, rd):
    return rd * ((1.0 + t / (rd * cl)) * _exp2(-t / (rd * cl)) - 1)


@triton.jit
def _y(t, t0, dt, cl, rd):
    t1 = t - t0
    v = tl.where(t1 <= dt, _y0(t1, cl, rd) / dt, (_y0(t1, cl, rd) - _y0(t1 - dt, cl, rd)) / dt)
    return tl.where(t1 <= 0, 0.0, v)


@triton.jit
def _dy(t, t0, dt, cl, rd):
    t1 = t - t0
    r = t1 <= dt
    pos = t1 > 0
    a_t0 = -_y0dt(t1, cl, rd) / dt
    a_dt = -_y0(t1, cl, rd) / (dt * dt)
    a_cl = _y0dcl(t1, cl, rd) / dt
    b_t0 = -(_y0dt(t1, cl, rd) - _y0dt(t1 - dt, cl, rd)) / dt
    b_dt = -(_y0(t1, cl, rd) + _y0(t1 - dt, cl, rd)) / (dt * dt) + _y0dt(t1 - dt, cl, rd) / dt
    b_cl = (_y0dcl(t1, cl, rd) - _y0dcl(t1 - dt, cl, rd)) / dt
    return (tl.where(pos, tl.where(r, a_t0, b_t0), 0.0), tl.where(pos, tl.where(r, a_dt, b_dt), 0.0),
            tl.where(pos, tl.where(r, a_cl, b_cl), 0.0))


@triton.jit
def _gate_delays(ix1, ix2, val, nn, bd, bs, slew, ce, vth, vl, vh, der, mask, K):
    tv = _nldm(ix1, ix2, val, nn, bd, slew, ce, mask, K)
    s = tl.maximum(_nldm(ix1, ix2, val, nn, bs, slew, ce, mask, K), 0.0) * der   # gateDelay clips at 0
    return tv, tv - s * (vth - vl) / (vh - vl), s


@triton.jit
def _newton(ix1, ix2, val, nn, bd, bs, slew, ce0, rd, ctot, vth, vl, vh, der, A, B, D, p1, p2, mask,
            ORDER3: tl.constexpr, K, ITERS: tl.constexpr):
    """DmpAlg::findDriverParams + newtonRaphson (attar.eval.timing.dmp.newton_step), all iterations in registers."""
    tv, tl_, s = _gate_delays(ix1, ix2, val, nn, bd, bs, slew, ce0, vth, vl, vh, der, mask, K)
    dt = s / (vh - vl)
    t0 = tv + tl.log(1.0 - vth) * rd * ce0 - vth * dt
    ce = ce0
    conv = ce0 != ce0                                         # all False
    fail = conv | ~mask
    t0, dt, ce, conv, fail = _newton_iter(ix1, ix2, val, nn, bd, bs, slew, rd, ctot, vth, vl, vh, der, A, B, D, p1, p2,
                                          mask, t0, dt, ce, conv, fail, ORDER3, K, ITERS)
    fail = fail | ~conv | (dt <= 0) | (ce < 0) | (ce > ctot + _k(1e-6, ce))
    return t0, dt, ce, fail


@triton.jit
def _newton_iter(ix1, ix2, val, nn, bd, bs, slew, rd, ctot, vth, vl, vh, der, A, B, D, p1, p2, mask,
                 t0, dt, ce, conv, fail, ORDER3: tl.constexpr, K, ITERS: tl.constexpr):
    """DmpAlg::newtonRaphson's iterations from (t0, dt, ce), in the inputs' precision; converged / failed lanes stay."""
    it = 0
    while (it < ITERS) & (tl.max((~conv & ~fail).to(tl.int32), 0) > 0):  # until every lane converged or failed
        it += 1
        if ORDER3:
            bad = (ce < 0) | (ce > ctot + _k(1e-6, ce)) | (dt <= 0)
        else:
            bad = conv & False
        ce_s = tl.maximum(ce, _k(1e-9, ce))
        tv, tl_, s = _gate_delays(ix1, ix2, val, nn, bd, bs, slew, ce_s, vth, vl, vh, der, mask, K)
        bad = bad | (s == 0)
        if ORDER3:
            dt_s = tl.where(dt <= 0, 1.0, dt)
        else:
            dt_s = tl.where(dt <= 0, (tl_ - tv) / 100, dt)
            dt = dt_s
        y50 = _y(tv, t0, dt_s, ce_s, rd) - vth
        y20 = _y(tl_, t0, dt_s, ce_s, rd) - vl
        a, b, c = _dy(tl_, t0, dt_s, ce_s, rd)
        d_, e, g = _dy(tv, t0, dt_s, ce_s, rd)
        if ORDER3:
            ct = tl.minimum(s / (vh - vl), _k(1.4, dt_s) * dt_s)
            e1 = _exp2(-p1 * ct); e2 = _exp2(-p2 * ct); erc = _exp2(-ct / (rd * ce_s))
            ipi = (A * ct + (B / p1) * (1.0 - e1) + (D / p2) * (1.0 - e2)) / (rd * ct * dt_s)
            ice = (rd * ce_s * ct - (rd * ce_s) * (rd * ce_s) * (1.0 - erc)) / (rd * ct * dt_s)
            fi = ipi - ice
            e1d = _exp2(-p1 * dt_s); e2d = _exp2(-p2 * dt_s); erd = _exp2(-dt_s / (rd * ce_s))
            i_ = (-A * dt_s + B * dt_s * e1d - (2 * B / p1) * (1.0 - e1d) + D * dt_s * e2d - (2 * D / p2) * (1.0 - e2d)
                  + rd * ce_s * (dt_s + dt_s * erd - 2 * rd * ce_s * (1.0 - erd))) / (rd * dt_s * dt_s * dt_s)
            k = (2 * rd * ce_s - dt_s - (2 * rd * ce_s + dt_s) * erd) / (dt_s * dt_s)
            h = 0.0
            f0 = -y20; f1 = -y50; f2 = -fi
            C0 = e * k - g * i_; C1 = -(d_ * k - g * h); C2 = d_ * i_ - e * h
            det = a * C0 + b * C1 + c * C2
            sing = det == 0
            det = tl.where(sing, 1.0, det)
            q0 = (C0 * f0 - (b * k - c * i_) * f1 + (b * g - c * e) * f2) / det
            q1 = (C1 * f0 + (a * k - c * h) * f1 - (a * g - c * d_) * f2) / det
            q2 = (C2 * f0 - (a * i_ - b * h) * f1 + (a * e - b * d_) * f2) / det
            tol = _k(0.01, t0)
            under = (tl.abs(q0) <= tl.abs(t0) * tol) & (tl.abs(q1) <= tl.abs(dt) * tol) & (tl.abs(q2) <= tl.abs(ce) * tol)
        else:
            det = a * e - b * d_
            sing = det == 0
            det = tl.where(sing, 1.0, det)
            q0 = (-y20 * e + y50 * b) / det
            q1 = (y20 * d_ - y50 * a) / det
            q2 = 0.0 * q0
            tol = _k(0.01, t0)
            under = (tl.abs(q0) <= tl.abs(t0) * tol) & (tl.abs(q1) <= tl.abs(dt) * tol)
        act = ~conv & ~fail
        big = _k(1e30, q0)
        finite = (q0 == q0) & (q1 == q1) & (q2 == q2) & (tl.abs(q0) < big) & (tl.abs(q1) < big) & (tl.abs(q2) < big)
        fail = fail | (act & (bad | sing | ~finite))
        act = act & ~fail
        t0 = tl.where(act, t0 + q0, t0)
        dt = tl.where(act, dt + q1, dt)
        ce = tl.where(act, ce + q2, ce)
        conv = conv | (act & under)
    return t0, dt, ce, conv, fail


@triton.jit
def _V0(t, k0, k1, k2, k3, k4, p1, p2):
    e1 = _exp2(-p1 * t); e2 = _exp2(-p2 * t)
    return k0 * (k1 + k2 * t + k3 * e1 + k4 * e2), k0 * (k2 - k3 * p1 * e1 - k4 * p2 * e2)


@triton.jit
def _Vl0(t, k0, k1, k2, k3, k4, p1, p2, p3):
    D1 = k0 * (k1 - k2 / p3)
    D3 = -p3 * k0 * k3 / (p1 - p3)
    nz = k4 != 0
    D4 = tl.where(nz, -p3 * k0 * k4 / (p2 - p3), 0.0)
    D5 = k0 * (k2 / p3 - k1 + p3 * k3 / (p1 - p3)) + tl.where(nz, k0 * p3 * k4 / (p2 - p3), 0.0)
    e1 = _exp2(-p1 * t); e2 = _exp2(-p2 * t); e3 = _exp2(-p3 * t)
    return D1 + t + D3 * e1 + D4 * e2 + D5 * e3, 1.0 - D3 * p1 * e1 - D4 * p2 * e2 - D5 * p3 * e3


@triton.jit
def _wave(t, k0, k1, k2, k3, k4, p1, p2, t0, dt, p3, LOAD: tl.constexpr):
    t1 = t - t0
    if LOAD:
        v1, d1 = _Vl0(t1, k0, k1, k2, k3, k4, p1, p2, p3)
        v2, d2 = _Vl0(t1 - dt, k0, k1, k2, k3, k4, p1, p2, p3)
    else:
        v1, d1 = _V0(t1, k0, k1, k2, k3, k4, p1, p2)
        v2, d2 = _V0(t1 - dt, k0, k1, k2, k3, k4, p1, p2)
    r = t1 <= dt
    v = tl.where(t1 <= 0, 0.0, tl.where(r, v1 / dt, (v1 - v2) / dt))
    d = tl.where(t1 <= 0, 0.0, tl.where(r, d1 / dt, (d1 - d2) / dt))
    return v, d


@triton.jit
def _find_root(x1, x2, target, k0, k1, k2, k3, k4, p1, p2, t0, dt, p3, on, LOAD: tl.constexpr, ITERS: tl.constexpr):
    """FindRoot.cc findRoot (attar.eval.timing.dmp.find_root) per lane; lanes with on False do not iterate (their result is
    unused). Returns (root, failed)."""
    y1, _d1 = _wave(x1, k0, k1, k2, k3, k4, p1, p2, t0, dt, p3, LOAD)
    y2, _d2 = _wave(x2, k0, k1, k2, k3, k4, p1, p2, t0, dt, p3, LOAD)
    y1 = y1 - target
    y2 = y2 - target
    bad = ((y1 > 0) & (y2 > 0)) | ((y1 < 0) & (y2 < 0))
    exact = (y1 == 0) | (y2 == 0)
    sw = y1 > 0
    a = tl.where(sw, x2, x1)
    b = tl.where(sw, x1, x2)
    root = (a + b) * 0.5
    root = tl.where(exact & ~bad, tl.where(y1 == 0, x1, x2), root)
    dx_prev = tl.abs(b - a)
    dx = dx_prev
    y, dy = _wave(root, k0, k1, k2, k3, k4, p1, p2, t0, dt, p3, LOAD)
    y = y - target
    conv = exact | bad | ~on
    it = 0
    while (it < ITERS) & (tl.max((~conv).to(tl.int32), 0) > 0):
        it += 1
        bis = ((((root - b) * dy - y) * ((root - a) * dy - y)) > 0) | (tl.abs(2.0 * y) > tl.abs(dx_prev * dy))
        nd = tl.where(bis, (b - a) * 0.5, y / tl.where(dy == 0, 1.0, dy))
        nr = tl.where(bis, a + nd, root - nd)
        act = ~conv
        dx_prev = tl.where(act, dx, dx_prev)
        dx = tl.where(act, nd, dx)
        root = tl.where(act, nr, root)
        conv = conv | (act & (tl.abs(dx) <= _k(0.01, root) * tl.abs(root)))
        y2, dy2 = _wave(root, k0, k1, k2, k3, k4, p1, p2, t0, dt, p3, LOAD)
        y2 = y2 - target
        act = ~conv
        a = tl.where(act & (y2 < 0), root, a)
        b = tl.where(act & (y2 >= 0), root, b)
        y = tl.where(act, y2, y)
        dy = tl.where(act, dy2, dy)
    return root, bad | ~conv


@triton.jit
def _gate_core(ix1, ix2, val, nn, lib, orf, slew, ctot, c1, rpi, vth, vl, vh, der, mask,
              K, NIT: tl.constexpr, RIT: tl.constexpr):
    """attar.eval.timing.dmp.gate for one lane per arc: (delay, driver slew, valid, k0..k4, p1, p2, t0, dt, vo_delay, ub)."""
    c1 = tl.minimum(c1, ctot)
    c2 = tl.maximum(ctot - c1, 0.0)
    bd = lib * 4 + orf
    bs = lib * 4 + 2 + orf
    # gateModelRd and setCeffAlgorithm
    d1 = _nldm(ix1, ix2, val, nn, bd, slew, ctot, mask, K)
    d2 = _nldm(ix1, ix2, val, nn, bd, slew, ctot + 1.0, mask, K)
    rd = -tl.log(vth) * tl.abs(d1 - d2)
    m3 = _k(1e-3, rd)
    cap_alg = (rd < _k(1e-5, rd)) | (rpi < rd * m3) | (c1 == 0) | (c1 < c2 * m3) | (rpi == 0)
    zc2 = ~cap_alg & (c2 < c1 * m3)
    pia = ~cap_alg & ~zc2
    rd_ = tl.where(cap_alg, 1.0, rd)
    rpi_ = tl.where(cap_alg, 1.0, rpi)
    c1_ = tl.where(cap_alg | (c1 <= 0), 1.0, c1)
    c2_ = tl.where(pia, c2, 1.0)
    z1 = 1.0 / (rpi_ * c1_)
    a = rpi_ * rd_ * c1_ * c2_
    b = rd_ * (c1_ + c2_) + rpi_ * c1_
    sq = tl.sqrt(tl.maximum(b * b - 4 * a, 0.0))
    p1p = (b + sq) / (2 * a)
    p2p = (b - sq) / (2 * a)
    p1p2 = p1p * p2p
    k2p = z1 / p1p2
    k1p = (1.0 - k2p * (p1p + p2p)) / p1p2
    k4p = (k1p * p1p + k2p) / (p2p - p1p)
    k3p = -k1p - k4p
    zz = (c1_ + c2_) / (rpi_ * c1_ * c2_)
    A = zz / p1p2
    B = (zz - p1p) / (p1p * (p1p - p2p))
    D = (zz - p2p) / (p2p * (p2p - p1p))
    p1z = 1.0 / (c1_ * (rd_ + rpi_))
    k0z = p1z / z1
    k1z = (p1z - z1) / (p1z * p1z)
    k0 = tl.where(pia, 1.0 / (rd_ * c2_), k0z)
    k1 = tl.where(pia, k1p, k1z)
    k2 = tl.where(pia, k2p, 1.0 / k0z)
    k3 = tl.where(pia, k3p, -k1z)
    k4 = tl.where(pia, k4p, 0.0)
    p1 = tl.where(pia, p1p, p1z)
    p2 = tl.where(pia, p2p, 1.0)
    ct = c1 + c2
    t0a, dta, cea, fa = _newton(ix1, ix2, val, nn, bd, bs, slew, ctot, rd_, ct, vth, vl, vh, der, A, B, D, p1p, p2p,
                                mask & pia, True, K, NIT)
    t0b, dtb, ceb, fb = _newton(ix1, ix2, val, nn, bd, bs, slew, c2_, rd_, ct, vth, vl, vh, der, A, B, D, p1p, p2p,
                                mask & pia & fa, True, K, NIT)
    use_b = fa & ~fb
    t0 = tl.where(use_b, t0b, t0a)
    dt = tl.where(use_b, dtb, dta)
    cep = tl.where(use_b, ceb, cea)
    pi_ok = pia & ~(fa & fb)
    t0z, dtz, _cez, fz = _newton(ix1, ix2, val, nn, bd, bs, slew, c1_, rd_, ct, vth, vl, vh, der, A, B, D, p1p, p2p,
                                 mask & zc2, False, K, NIT)
    zc_ok = zc2 & ~fz
    t0 = tl.where(zc2, t0z, t0)
    dt = tl.where(zc2, dtz, dt)
    ceff = tl.where(pi_ok, cep, tl.where(zc2, c1, ctot))
    e9 = _k(1e-9, ceff)
    tab_d = _nldm(ix1, ix2, val, nn, bd, slew, tl.maximum(ceff, e9), mask, K)
    tab_s = tl.maximum(_nldm(ix1, ix2, val, nn, bs, slew, tl.maximum(ceff, e9), mask, K), 0.0)
    dt = tl.where(dt > 0, dt, 1.0)
    ub = tl.where(pia, t0 + dt + (c1 + c2) * (rd_ + rpi_) * 2.0, t0 + dt + c1 * (rd_ + rpi_) * 2.0)
    one = ub * 0.0 + 1.0
    on = mask & (pi_ok | zc_ok)                               # lanes that use the driver waveform
    vo_d, f1 = _find_root(t0, ub, vth, k0, k1, k2, k3, k4, p1, p2, t0, dt, one, on, False, RIT)
    tlo, f2 = _find_root(t0, vo_d, vl, k0, k1, k2, k3, k4, p1, p2, t0, dt, one, on, False, RIT)
    thi, f3 = _find_root(vo_d, ub, vh, k0, k1, k2, k3, k4, p1, p2, t0, dt, one, on, False, RIT)
    vo_fail = f1 | f2 | f3
    wave_ok = (pi_ok | zc_ok) & ~vo_fail
    delay = tl.where(zc_ok & ~vo_fail, vo_d, tab_d)
    dslew = tl.where(wave_ok, (thi - tlo) / der, tab_s)
    zc_bad = zc2 & (fz | vo_fail)
    zd = _nldm(ix1, ix2, val, nn, bd, slew, tl.maximum(c1_, e9), mask, K)
    zs = tl.maximum(_nldm(ix1, ix2, val, nn, bs, slew, tl.maximum(c1_, e9), mask, K), 0.0)
    delay = tl.where(zc_bad, zd, delay)
    dslew = tl.where(zc_bad, zs, dslew)
    return delay, dslew, wave_ok, k0, k1, k2, k3, k4, p1, p2, t0, dt, vo_d, ub, pia | zc2


@triton.jit
def _gate_dev(ix1, ix2, val, nn, lib, orf, slew, ctot, c1, rpi, vth, vl, vh, der, mask,
              K, NIT: tl.constexpr, RIT: tl.constexpr, MODE: tl.constexpr = 1):
    """_gate_core per MODE: 2, in float64 (OpenSTA's precision: on strongly resistive nets float32 fails, or worse,
    converges to a wrong waveform); 1, in float32 with the lanes whose Pi / ZeroC2 waveform failed recomputed in
    float64; 0, float32 only. Delay and slew come back in float32, the waveform state in the computing precision."""
    if MODE == 2:
        F = tl.float64
        delay, dslew, ok, k0, k1, k2, k3, k4, p1, p2, t0, dt, vo, ub, used = _gate_core(
            ix1, ix2, val, nn, lib, orf, slew.to(F), ctot.to(F), c1.to(F), rpi.to(F), vth.to(F), vl.to(F), vh.to(F),
            der.to(F), mask, K, NIT, RIT)
        delay = delay.to(tl.float32); dslew = dslew.to(tl.float32)
    else:
        delay, dslew, ok, k0, k1, k2, k3, k4, p1, p2, t0, dt, vo, ub, used = _gate_core(
            ix1, ix2, val, nn, lib, orf, slew, ctot, c1, rpi, vth, vl, vh, der, mask, K, NIT, RIT)
        redo = mask & used & ~ok
        if MODE == 1 and tl.max(redo.to(tl.int32), 0) > 0:
            F = tl.float64
            D_, S_, O_, a0, a1, a2, a3, a4, q1, q2, u0, u1, vd, ud, _u = _gate_core(
                ix1, ix2, val, nn, lib, orf, slew.to(F), ctot.to(F), c1.to(F), rpi.to(F), vth.to(F), vl.to(F),
                vh.to(F), der.to(F), redo, K, NIT, RIT)
            f = tl.float32
            delay = tl.where(redo, D_.to(f), delay); dslew = tl.where(redo, S_.to(f), dslew)
            ok = tl.where(redo, O_, ok)
            k0 = tl.where(redo, a0.to(f), k0); k1 = tl.where(redo, a1.to(f), k1); k2 = tl.where(redo, a2.to(f), k2)
            k3 = tl.where(redo, a3.to(f), k3); k4 = tl.where(redo, a4.to(f), k4)
            p1 = tl.where(redo, q1.to(f), p1); p2 = tl.where(redo, q2.to(f), p2)
            t0 = tl.where(redo, u0.to(f), t0); dt = tl.where(redo, u1.to(f), dt)
            vo = tl.where(redo, vd.to(f), vo); ub = tl.where(redo, ud.to(f), ub)
    return delay, dslew, ok, k0, k1, k2, k3, k4, p1, p2, t0, dt, vo, ub


@triton.jit
def _load_dev(valid, k0, k1, k2, k3, k4, p1, p2, t0, dt, vo_d, ub, ds, vth, vl, vh, der, elm, rise,
              lvth, lvl, lvh, lder, RIT: tl.constexpr, MODE: tl.constexpr = 1):
    """_load_core per MODE (see _gate_dev); returns (wire delay, load slew) in float32."""
    if MODE == 2:
        F = tl.float64
        w, s, bad = _load_core(valid, k0.to(F), k1.to(F), k2.to(F), k3.to(F), k4.to(F), p1.to(F), p2.to(F),
                               t0.to(F), dt.to(F), vo_d.to(F), ub.to(F), ds.to(F), vth.to(F), vl.to(F), vh.to(F),
                               der.to(F), elm.to(F), rise, lvth.to(F), lvl.to(F), lvh.to(F), lder.to(F), RIT)
        w = w.to(tl.float32); s = s.to(tl.float32)
    else:
        w, s, bad = _load_core(valid, k0, k1, k2, k3, k4, p1, p2, t0, dt, vo_d, ub, ds, vth, vl, vh, der, elm, rise,
                               lvth, lvl, lvh, lder, RIT)
        if MODE == 1 and tl.max(bad.to(tl.int32), 0) > 0:
            F = tl.float64
            w2, s2, _b = _load_core(valid & bad, k0.to(F), k1.to(F), k2.to(F), k3.to(F), k4.to(F), p1.to(F),
                                    p2.to(F), t0.to(F), dt.to(F), vo_d.to(F), ub.to(F), ds.to(F), vth.to(F), vl.to(F),
                                    vh.to(F), der.to(F), elm.to(F), rise, lvth.to(F), lvl.to(F), lvh.to(F),
                                    lder.to(F), RIT)
            w = tl.where(bad, w2.to(tl.float32), w); s = tl.where(bad, s2.to(tl.float32), s)
    return w, s


@triton.jit
def _load_core(valid, k0, k1, k2, k3, k4, p1, p2, t0, dt, vo_d, ub, ds, vth, vl, vh, der, elm, rise,
               lvth, lvl, lvh, lder, RIT: tl.constexpr):
    """attar.eval.timing.dmp.load + threshold_adjust for one lane per load: (wire delay, load slew, waveform failed)."""
    small = (elm == 0) | (elm < ds * _k(1e-3, ds)) | ~valid
    e = tl.where(small, 1.0, elm)
    p3 = 1.0 / e
    t_up = ub + e * 2.0
    on = ~small
    ld, f1 = _find_root(t0, t_up, vth, k0, k1, k2, k3, k4, p1, p2, t0, dt, p3, on, True, RIT)
    tlo, f2 = _find_root(t0, ld, vl, k0, k1, k2, k3, k4, p1, p2, t0, dt, p3, on, True, RIT)
    thi, f3 = _find_root(ld, t_up, vh, k0, k1, k2, k3, k4, p1, p2, t0, dt, p3, on, True, RIT)
    fail = f1 | f2 | f3
    delay = ld - vo_d
    slew = (thi - tlo) / der
    delay = tl.where(delay < 0, elm, delay)
    slew = tl.maximum(slew, ds)
    use = ~small & ~fail
    w = tl.where(use, delay, elm)
    s = tl.where(use, slew, ds)
    # thresholdAdjust to the load's library
    dd = vh - vl
    delta = s * ((lvth - vth) / dd)
    w = w + tl.where(rise, delta, -delta)
    s = s * (((lvh - lvl) / lder) / (dd / der))
    return w, s, ~small & fail


@triton.jit(do_not_specialize=['N', 'NT', 'K'])
def stage_gate_kernel(ix1, ix2, val, nn, tthr, lib_p, fi_p, t_p, orf_p, net_p, t0_p, tag_p, s0_p, arr_p, pi_p,
                      amax, amin, smax, smin, st_o, N, LMIN,
                      NT, K, NIT: tl.constexpr, RIT: tl.constexpr, BLOCK: tl.constexpr, MODE: tl.constexpr):
    """One level's arcs, 2N lanes (max analysis, then min): DMP gate delay and driver slew, the driver pin's arrivals
    (per tag) and slews by float atomics, and per lane the row its loads need (STATE + delay, arr) in st_o.
    fi < 0: a launch arc (arrival t0 into tag at its clock pin, slew s0: the clock's transition). arr bit 0 clear: an arc
    of delay calculation only (its slews count, as every arc's in OpenSTA's graph delay calculation; no arrivals);
    bit 1: an arc that does not annotate its loads (a latch D -> Q arc, GraphDelayCalc::annotateDelaysSlews).
    LMIN: the min lanes read Liberty arc lib + LMIN (an Early library's tables after the Late ones; 0: one library)."""
    l = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = l < 2 * N
    mn = l >= N
    c = tl.where(mn, l - N, l)
    lib = tl.load(lib_p + c, mask=mask, other=0)
    lib = lib + tl.where(mn, LMIN, 0)
    fi = tl.load(fi_p + c, mask=mask, other=-1)
    t = tl.load(t_p + c, mask=mask, other=0)
    orf = tl.load(orf_p + c, mask=mask, other=0)
    net = tl.load(net_p + c, mask=mask, other=0)
    launch = fi < 0
    t0l = tl.load(t0_p + c, mask=mask, other=0.0)
    tagl = tl.load(tag_p + c, mask=mask, other=0)
    fis = tl.maximum(fi, 0)
    INF = float('inf')
    sx = tl.load(smax + fis, mask=mask & ~launch, other=0.0)
    sn = tl.load(smin + fis, mask=mask & ~launch, other=0.0)
    slew = tl.where(mn, tl.where(sn < INF, sn, sx), sx)
    slew = tl.where(launch, tl.load(s0_p + c, mask=mask, other=0.0), slew)      # launch: the clock pin's slew
    pb = pi_p + (net * 4 + orf + 2 * mn.to(tl.int32)) * 3
    cn = tl.load(pb, mask=mask, other=1.0); rr = tl.load(pb + 1, mask=mask, other=0.0); cf = tl.load(pb + 2, mask=mask, other=0.0)
    tb = tthr + (lib * 2 + orf) * 4
    vth = tl.load(tb, mask=mask, other=0.5); vl = tl.load(tb + 1, mask=mask, other=0.2)
    vh = tl.load(tb + 2, mask=mask, other=0.8); der = tl.load(tb + 3, mask=mask, other=1.0)
    delay, ds, ok, k0, k1, k2, k3, k4, p1, p2, t0, dt, vo, ub = _gate_dev(
        ix1, ix2, val, nn, lib, orf, slew, cn + cf, cf, rr, vth, vl, vh, der, mask, K, NIT, RIT, MODE)
    ti = t * 2 + orf
    arr_b = tl.load(arr_p + c, mask=mask, other=1)
    arr = (arr_b & 1) != 0
    for g in range(NT):
        ax = tl.load(amax + fis * NT + g, mask=mask & ~launch, other=-INF)
        an = tl.load(amin + fis * NT + g, mask=mask & ~launch, other=INF)
        ax = tl.where(launch, tl.where(tagl == g, t0l, -INF), ax) + delay
        an = tl.where(launch, tl.where(tagl == g, t0l, INF), an) + delay
        tl.atomic_max(amax + ti * NT + g, ax, mask=mask & ~mn & arr & (ax > -INF))
        tl.atomic_min(amin + ti * NT + g, an, mask=mask & mn & arr & (an < INF))
    tl.atomic_max(smax + ti, ds, mask=mask & ~mn)
    tl.atomic_min(smin + ti, ds, mask=mask & mn)
    so = st_o + l * 20
    tl.store(so + 0, ok.to(tl.float32), mask=mask)
    tl.store(so + 1, k0, mask=mask); tl.store(so + 2, k1, mask=mask); tl.store(so + 3, k2, mask=mask)
    tl.store(so + 4, k3, mask=mask); tl.store(so + 5, k4, mask=mask); tl.store(so + 6, p1, mask=mask)
    tl.store(so + 7, p2, mask=mask); tl.store(so + 8, t0, mask=mask); tl.store(so + 9, dt, mask=mask)
    tl.store(so + 10, vo, mask=mask); tl.store(so + 11, ub, mask=mask); tl.store(so + 12, ds, mask=mask)
    tl.store(so + 13, vth, mask=mask); tl.store(so + 14, vl, mask=mask); tl.store(so + 15, vh, mask=mask)
    tl.store(so + 16, der, mask=mask); tl.store(so + 17, delay, mask=mask); tl.store(so + 18, arr.to(tl.float32), mask=mask)
    tl.store(so + 19, ((arr_b & 2) != 0).to(tl.float32), mask=mask)


@triton.jit(do_not_specialize=['N', 'M', 'NT'])
def stage_load_kernel(st_p, ea_p, en_p, fi_p, orf_p, t0_p, tag_p, nto_p, elm_p, sthr_p,
                      amax, amin, smax, smin, w_o, N, M,
                      NT, RIT: tl.constexpr, BLOCK: tl.constexpr, MODE: tl.constexpr):
    """One level's loads, 2M lanes (max analysis, then min): DMP wire delay and load slew from the arc's row of
    stage_gate_kernel, threshold adjustment, the load pin's slews by float atomics (not from an arc that does not
    annotate its loads); every lane's wire delay in w_o (2M,: max, then min). The loads' arrivals are the caller's
    (stage: the driver's arrival + the largest wire delay of its arcs, as OpenSTA's graph delay calculation keeps
    one wire delay per wire edge and transition)."""
    l = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = l < 2 * M
    mn = l >= M
    e = tl.where(mn, l - M, l)
    c = tl.load(ea_p + e, mask=mask, other=0)
    a = tl.load(en_p + e, mask=mask, other=0)
    row = st_p + (c + N * mn.to(tl.int32)) * 20
    ok = tl.load(row, mask=mask, other=0.0) > 0.5
    k0 = tl.load(row + 1, mask=mask, other=1.0); k1 = tl.load(row + 2, mask=mask, other=0.0)
    k2 = tl.load(row + 3, mask=mask, other=0.0); k3 = tl.load(row + 4, mask=mask, other=0.0)
    k4 = tl.load(row + 5, mask=mask, other=0.0); p1 = tl.load(row + 6, mask=mask, other=1.0)
    p2 = tl.load(row + 7, mask=mask, other=1.0); t0 = tl.load(row + 8, mask=mask, other=0.0)
    dt = tl.load(row + 9, mask=mask, other=1.0); vo = tl.load(row + 10, mask=mask, other=0.0)
    ub = tl.load(row + 11, mask=mask, other=1.0); ds = tl.load(row + 12, mask=mask, other=0.0)
    vth = tl.load(row + 13, mask=mask, other=0.5); vl = tl.load(row + 14, mask=mask, other=0.2)
    vh = tl.load(row + 15, mask=mask, other=0.8); der = tl.load(row + 16, mask=mask, other=1.0)
    nol = tl.load(row + 19, mask=mask, other=0.0) > 0.5
    orf = tl.load(orf_p + c, mask=mask, other=0)
    sk = tl.load(nto_p + a, mask=mask, other=0)
    elm = tl.load(elm_p + a * 4 + orf + 2 * mn.to(tl.int32), mask=mask, other=0.0)
    lb = sthr_p + (sk * 2 + orf) * 4
    lvth = tl.load(lb, mask=mask, other=0.5); lvl = tl.load(lb + 1, mask=mask, other=0.2)
    lvh = tl.load(lb + 2, mask=mask, other=0.8); lder = tl.load(lb + 3, mask=mask, other=1.0)
    w, sl = _load_dev(ok, k0, k1, k2, k3, k4, p1, p2, t0, dt, vo, ub, ds, vth, vl, vh, der, elm, orf == 0,
                      lvth, lvl, lvh, lder, RIT, MODE)
    tl.store(w_o + l, w.to(tl.float32), mask=mask)
    si = sk * 2 + orf
    tl.atomic_max(smax + si, sl, mask=mask & ~mn & ~nol)
    tl.atomic_min(smin + si, sl, mask=mask & mn & ~nol)


BLOCK = 128
# the delay model's precision (attar.eval.timing.sta.Timer precision=): 'double' (OpenSTA's), 'retry' (float32, the lanes whose
# waveform fails recomputed in float64), 'single'
MODES = {'single': 0, 'retry': 1, 'double': 2}


def stage(tables, lev, sthr, pi, elm, nto, amax, amin, smax, smin, precision='double', lmin=0):
    """One level of the timer on the GPU: stage_gate_kernel then stage_load_kernel. tables: (ix1, ix2, val, n32, thr);
    lev: the level's static arrays (lib, fi, t, orf, net, t0, tag, ea, en, s0, arr); precision: see MODES. Returns the
    gate delay of every arc (N,) and wire delay of every load (M,), float32, of the max analysis then of the min:
    (dmax, wmax, dmin, wmin), for required times and CRPR. lmin: where the min analysis's tables start (Liberty arc
    a of the min lanes is a + lmin)."""
    mode = MODES[precision]
    ix1, ix2, val, n32, thr = tables
    lib, fi, t, orf, net, t0, tag, ea, en, s0, arr = lev
    N, M = len(lib), len(ea)
    w = torch.empty(2 * M, device=amax.device)
    if not N:
        e = torch.empty(0, device=amax.device)
        return e, w[:M], e, w[M:]
    NT = amax.shape[1]
    st = torch.empty(2 * N, 20, device=amax.device, dtype=torch.float64 if mode == 2 else torch.float32)
    stage_gate_kernel[(triton.cdiv(2 * N, BLOCK),)](ix1, ix2, val, n32, thr, lib, fi, t, orf, net, t0, tag, s0, arr, pi,
                                                    amax, amin, smax, smin, st, N, int(lmin),
                                                    NT=NT, K=ix1.shape[-1], NIT=NEWTON_MAX_ITER, RIT=ROOT_N, BLOCK=BLOCK,
                                                    MODE=mode, enable_fp_fusion=False)
    if M:
        stage_load_kernel[(triton.cdiv(2 * M, BLOCK),)](st, ea, en, fi, orf, t0, tag, nto, elm, sthr,
                                                        amax, amin, smax, smin, w, N, M, NT=NT, RIT=ROOT_N,
                                                        BLOCK=BLOCK, MODE=mode, enable_fp_fusion=False)
    return st[:N, 17].float(), w[:M], st[N:, 17].float(), w[M:]

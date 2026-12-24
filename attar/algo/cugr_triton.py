"""The layer DP of attar.algo.cugr (_Batch.run) as Triton kernels, level by level of the trees: per level the nodes'
span DP over their children's range minima (one program per node), their edges' candidate paths (one program per
node and block of candidates), then per node the lowest candidate and its range minima; and one launch per level for
the traceback. Node-level parallelism as InstantGR's (Liu et al., ICCAD 2024); the same recurrences and
costs as the torch path in cugr.py, which stays the reference and the CPU path."""
import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice


@triton.jit
def _cand(k, px, py, cx, cy, nx, ny, margin, ZK: tl.constexpr, ZD: tl.constexpr):
    """Candidate k of the edge (p -> c): (type, middle, valid) as cugr._candidates."""
    st_h = py == cy
    st_v = px == cx
    t = tl.where(k < 2, k, (k - 2) // ZD)
    j = (k - 2) % ZD
    a = tl.where(t == 0, px, py)
    b = tl.where(t == 0, cx, cy)
    n = tl.where(t == 0, nx, ny)
    lo = tl.maximum(tl.minimum(a, b) - margin, 0)
    hi = tl.minimum(tl.maximum(a, b) + margin, n - 1)
    w = hi - lo + 1
    m = tl.where(w > ZK, lo + (j * (w - 1)) // tl.maximum(ZK - 1, 1), lo + j)
    m = tl.minimum(m, hi)
    vz = (j < w) & ~tl.where(t == 0, st_h, st_v)
    mid = tl.where(k == 0, cx, tl.where(k == 1, cy, m))
    val = tl.where(k == 0, True, tl.where(k == 1, ~st_h & ~st_v, vz))
    return t, mid, val


@triton.jit
def _leg(PH, PV, okh, okv, hz, line, a, b, nx, ny, lv, L: tl.constexpr, DT: tl.constexpr):
    """A leg's cost on the layers lv (a vector): inf on layers that cannot carry it; 0 if a == b."""
    lo = tl.minimum(a, b)
    hi = tl.maximum(a, b)
    lm = lv < L
    lh = tl.minimum(line, ny - 1)
    lvv = tl.minimum(line, nx - 1)
    bh = (lv * ny + lh) * nx
    bv = (lv * nx + lvv) * ny
    ch = tl.load(PH + bh + tl.minimum(hi, nx - 1), mask=lm & hz, other=0.0) \
        - tl.load(PH + bh + tl.minimum(lo, nx - 1), mask=lm & hz, other=0.0)
    cv = tl.load(PV + bv + tl.minimum(hi, ny - 1), mask=lm & ~hz, other=0.0) \
        - tl.load(PV + bv + tl.minimum(lo, ny - 1), mask=lm & ~hz, other=0.0)
    ok = tl.where(hz, tl.load(okh + lv, mask=lm, other=0), tl.load(okv + lv, mask=lm, other=0)) != 0
    c = tl.where(ok, tl.where(hz, ch, cv), float('inf'))
    return tl.where(lo == hi, 0.0, c).to(DT)


@triton.jit(do_not_specialize=['s', 'nx', 'ny'])
def _dp_node(s, VC, X, Y, FL, FH, CPTR, CIDX, COST, SLO, SHI, RM, nx, ny, AV, VRP, LAM, L: tl.constexpr,
             LP: tl.constexpr, DT: tl.constexpr, TIM: tl.constexpr):
    """Node DP: tot[lo, hi] = vias lo..hi + the children's range minima (spans cover the pins' layers); per layer l
    the lowest span through l (COST, SLO, SHI)."""
    i = s + tl.program_id(0)
    INF = float('inf')
    ar = tl.arange(0, LP)
    lo = ar[:, None]
    hi = ar[None, :]
    lm2 = (lo < L) & (hi < L)
    x = tl.load(X + i)
    y = tl.load(Y + i)
    S = tl.zeros([LP, LP], dtype=DT)
    c0 = tl.load(CPTR + i)
    c1 = tl.load(CPTR + i + 1)
    for c in range(c0, c1):
        cc = tl.load(CIDX + c)
        S += tl.load(RM + cc * L * L + lo * L + hi, mask=lm2, other=0.0)
    vn = tl.load(VC + y * nx + x + ar * ny * nx, mask=ar < L, other=0.0).to(DT)
    if TIM:     # timing: the via stacks' resistance, weighted by the node's downstream load (cugr._Batch.run)
        vrp = tl.load(VRP + ar, mask=ar < L, other=0.0)
        vn = vn + (tl.load(LAM + 1) * tl.load(AV + i) * vrp).to(DT)
    vlo = vn[:, None]
    vhi = vn[None, :]
    fl = tl.load(FL + i)
    fh = tl.load(FH + i)
    tot = tl.where((lo <= hi) & (lo <= fl) & (hi >= fh) & lm2, vhi - vlo + S, INF)
    for l in tl.static_range(L):
        v = tl.where((lo <= l) & (hi >= l), tot, INF)
        mr, ah = tl.min(v, 1, return_indices=True, return_indices_tie_break_left=True)
        m, al = tl.min(mr, 0, return_indices=True, return_indices_tie_break_left=True)
        tl.store(COST + i * L + l, m)
        tl.store(SLO + i * L + l, al.to(tl.int64))
        tl.store(SHI + i * L + l, tl.sum(tl.where(ar == al, ah, 0)).to(tl.int64))


@triton.jit(do_not_specialize=['s', 'nx', 'ny', 'margin'])
def _dp_edge(s, PH, PV, VC, okh, okv, X, Y, PAR, COST, A1, A2, PM, PK, nx, ny, margin, AR, AC, RL, CL, VRP, LAM,
             L: tl.constexpr, LP: tl.constexpr, ZK: tl.constexpr, ZD: tl.constexpr, DT: tl.constexpr,
             KB: tl.constexpr, NB: tl.constexpr, TIM: tl.constexpr):
    """Edge DP of the candidates blk * KB.. of the node's edge to its parent: per candidate its legs and bends with
    the node's COST at the far end; per parent-side layer the block's lowest (PM, PK: the first lowest k)."""
    i = s + tl.program_id(0)
    blk = tl.program_id(1)
    INF = float('inf')
    ar = tl.arange(0, LP)
    p = tl.load(PAR + i)
    if p >= 0:
        x = tl.load(X + i)
        y = tl.load(Y + i)
        costv = tl.load(COST + i * L + ar, mask=ar < L, other=INF).to(DT)
        px = tl.load(X + p)
        py = tl.load(Y + p)
        K: tl.constexpr = 2 + 2 * ZK
        kb = tl.arange(0, KB)
        lr = ar[None, :]
        k0 = blk * KB
        k = k0 + kb
        km = k < K
        t, mid, val = _cand(k, px, py, x, y, nx, ny, margin, ZK, ZD)
        t0 = (t == 0)[:, None]
        mid2 = mid[:, None]
        W1 = _leg(PH, PV, okh, okv, t0, tl.where(t0, py, px), tl.where(t0, px, py), mid2, nx, ny, lr, L, DT)
        W2 = _leg(PH, PV, okh, okv, ~t0, mid2, tl.where(t0, py, px), tl.where(t0, y, x), nx, ny, lr, L, DT)
        W3 = _leg(PH, PV, okh, okv, t0, tl.where(t0, y, x), mid2, tl.where(t0, x, y), nx, ny, lr, L, DT)
        b1 = VC + tl.where(t0, py, mid2) * nx + tl.where(t0, mid2, px)
        b2 = VC + tl.where(t0, y, mid2) * nx + tl.where(t0, mid2, x)
        lm_ = (lr < L) & km[:, None]
        v1 = tl.load(b1 + lr * ny * nx, mask=lm_, other=0.0).to(DT)
        v2 = tl.load(b2 + lr * ny * nx, mask=lm_, other=0.0).to(DT)
        if TIM:     # timing: per leg its length x lam um (aR r_l + aC c_l); the bends' vias x lam aR
            lmv = ar < L
            ari = tl.load(AR + i)
            lamu = tl.load(LAM)                 # (lam x um, lam: float64, as the torch DP's)
            lam = tl.load(LAM + 1)
            wl_l = (lamu * (ari * tl.load(RL + ar, mask=lmv, other=0.0)
                            + tl.load(AC + i) * tl.load(CL + ar, mask=lmv, other=0.0))).to(DT)[None, :]
            vb = (lam * ari * tl.load(VRP + ar, mask=lmv, other=0.0)).to(DT)[None, :]
            W1 += tl.abs(mid2 - tl.where(t0, px, py)).to(DT) * wl_l
            W2 += tl.abs(tl.where(t0, y, x) - tl.where(t0, py, px)).to(DT) * wl_l
            W3 += tl.abs(tl.where(t0, x, y) - mid2).to(DT) * wl_l
            v1 += vb
            v2 += vb
        C3 = tl.where(lr < L, W3 + costv[None, :], INF)
        B2, g2 = tl.min(tl.abs(v2[:, None, :] - v2[:, :, None]) + C3[:, None, :], 2, return_indices=True,
                        return_indices_tie_break_left=True)
        C2 = tl.where(lr < L, W2 + B2, INF)
        B1, g1 = tl.min(tl.abs(v1[:, None, :] - v1[:, :, None]) + C2[:, None, :], 2, return_indices=True,
                        return_indices_tie_break_left=True)
        link = tl.where(val[:, None] & km[:, None] & (lr < L), W1 + B1, INF)
        ka = (i * K + k[:, None]) * L + lr
        tl.store(A1 + ka, g1.to(tl.uint8), mask=lm_)
        tl.store(A2 + ka, g2.to(tl.uint8), mask=lm_)
        cm, ck = tl.min(link, 0, return_indices=True, return_indices_tie_break_left=True)
        tl.store(PM + (i * NB + blk) * LP + ar, cm)
        tl.store(PK + (i * NB + blk) * LP + ar, k0 + ck)


@triton.jit(do_not_specialize=['s'])
def _dp_reduce(s, PAR, PM, PK, RM, RMA, BK, L: tl.constexpr, LP: tl.constexpr, NB: tl.constexpr,
               NBP: tl.constexpr, DT: tl.constexpr):
    """Per layer the lowest candidate over the blocks (the first block on ties: the lowest k, as one pass over k),
    then the range minima RM[lo, hi] = min over lo <= l <= hi and their (first) arguments RMA."""
    i = s + tl.program_id(0)
    INF = float('inf')
    ar = tl.arange(0, LP)
    p = tl.load(PAR + i)
    if p >= 0:
        bb = tl.arange(0, NBP)[:, None]
        lr = ar[None, :]
        pm = tl.load(PM + (i * NB + bb) * LP + lr, mask=bb < NB, other=INF)
        pk = tl.load(PK + (i * NB + bb) * LP + lr, mask=bb < NB, other=0)
        Mc, cb = tl.min(pm, 0, return_indices=True, return_indices_tie_break_left=True)
        bk = tl.sum(tl.where(bb == cb[None, :], pk, 0), 0)
        lmv = ar < L
        tl.store(BK + i * L + ar, bk.to(tl.int32), mask=lmv)
        cur = tl.full([LP], INF, DT)                # per lo: the running minimum over l = lo..h, its first argument
        arg = tl.zeros([LP], dtype=tl.int32)        # (0 where all inf)
        for h in tl.static_range(L):
            mh = tl.min(tl.where(ar == h, Mc, INF), 0)
            upd = (ar <= h) & (mh < cur)
            first = ar == h
            cur = tl.where(upd | first, mh, cur)
            arg = tl.where(upd | first, h, arg)
            tl.store(RM + i * L * L + ar * L + h, tl.where(ar <= h, cur, INF), mask=lmv)
            tl.store(RMA + i * L * L + ar * L + h, tl.where(cur < INF, arg, 0).to(tl.uint8), mask=lmv)


@triton.jit(do_not_specialize=['s', 'nx', 'ny', 'margin'])
def _trace_level(s, X, Y, PAR, SLO, SHI, RMA, BK, A1, A2, LAY, L1, L2, CT, CM, nx, ny, margin, L: tl.constexpr,
                 ZK: tl.constexpr, ZD: tl.constexpr):
    i = s + tl.program_id(0)
    p = tl.load(PAR + i)
    pl = tl.load(LAY + p)
    plo = tl.load(SLO + p * L + pl)
    phi = tl.load(SHI + p * L + pl)
    x1 = tl.load(RMA + i * L * L + plo * L + phi).to(tl.int64)
    kk = tl.load(BK + i * L + x1).to(tl.int64)
    x2 = tl.load(A1 + (i * (2 + 2 * ZK) + kk) * L + x1).to(tl.int64)
    x3 = tl.load(A2 + (i * (2 + 2 * ZK) + kk) * L + x2).to(tl.int64)
    t, mid, _ = _cand(kk, tl.load(X + p), tl.load(Y + p), tl.load(X + i), tl.load(Y + i), nx, ny, margin, ZK, ZD)
    tl.store(LAY + i, x3)
    tl.store(L1 + i, x1)
    tl.store(L2 + i, x2)
    tl.store(CT + i, t.to(tl.int64))
    tl.store(CM + i, mid.to(tl.int64))


_KB = 8                                 # candidates evaluated together in the edge DP


def run(B, margin, zk, fp32=True):
    """_Batch.run on the GPU: the arrays B.lay, l1, l2, slo, shi, ctyp, cmid are set from. fp32: the DP's sums and
    minima in single precision (the edge cost prefixes stay double; leg costs are their differences), else double as
    the torch path (then the same decisions)."""
    G, dev = B.G, B.dev
    L = G.L
    LP = max(2, triton.next_power_of_2(L))
    K = 2 + 2 * zk
    n = len(B.nodes)
    dt = torch.float32 if fp32 else torch.float64
    cost = torch.empty((n, L), dtype=dt, device=dev)
    slo = torch.empty((n, L), dtype=torch.long, device=dev); shi = torch.empty_like(slo)
    RM = torch.empty((n, L, L), dtype=dt, device=dev)
    RMA = torch.empty((n, L, L), dtype=torch.uint8, device=dev)
    BK = torch.empty((n, L), dtype=torch.int32, device=dev)      # (the candidate: K = 2 + 2 zk may pass 255)
    A1 = torch.empty((n, K, L), dtype=torch.uint8, device=dev); A2 = torch.empty_like(A1)
    okh = G.okh.to(torch.int8); okv = G.okv.to(torch.int8)
    PH, PV, VC = G.PH.contiguous(), G.PV.contiguous(), G.VC.contiguous()
    nx, ny = G.nx, G.ny
    KB = _KB if zk else 2
    NB = (K + KB - 1) // KB
    DT = tl.float32 if fp32 else tl.float64
    PM = torch.empty((n, NB, LP), dtype=dt, device=dev)
    PK = torch.empty((n, NB, LP), dtype=torch.int32, device=dev)
    tim = getattr(B, 'tim', None)
    if tim is not None:     # (aR, aC, aV per node; r, c, via-resistance prefix per layer; lam x um, lam)
        f = lambda v: v.to(torch.float64).contiguous()  # noqa: E731
        AR_, AC_, AV_, RL_, CL_, VRP_ = (f(t) for t in tim[:6])
        LAM = torch.tensor([float(tim[6]), float(tim[7])], dtype=torch.float64, device=dev)   # (a float argument
    else:                                                                                   # would be float32)
        AR_ = AC_ = AV_ = RL_ = CL_ = VRP_ = torch.zeros(1, dtype=torch.float64, device=dev)
        LAM = torch.zeros(2, dtype=torch.float64, device=dev)
    TIM = tim is not None
    for _, s, e in reversed(B.levels):
        _dp_node[(e - s,)](s, VC, B.x, B.y, B.fl, B.fh, B.cptr, B.cidx, cost, slo, shi, RM, nx, ny, AV_, VRP_, LAM,
                           L=L, LP=LP, DT=DT, TIM=TIM, num_warps=1)
        _dp_edge[(e - s, NB)](s, PH, PV, VC, okh, okv, B.x, B.y, B.parent, cost, A1, A2, PM, PK, nx, ny, margin, AR_,
                              AC_, RL_, CL_, VRP_, LAM, L=L, LP=LP, ZK=zk, ZD=max(zk, 1), DT=DT, KB=KB, NB=NB,
                              TIM=TIM, num_warps=4 if zk else 2)
        _dp_reduce[(e - s,)](s, B.parent, PM, PK, RM, RMA, BK, L=L, LP=LP, NB=NB,
                             NBP=max(2, triton.next_power_of_2(NB)), DT=DT, num_warps=1)
    lay = torch.zeros(n, dtype=torch.long, device=dev)
    l1 = torch.zeros(n, dtype=torch.long, device=dev); l2 = torch.zeros_like(l1)
    ct = torch.zeros(n, dtype=torch.long, device=dev); cm = torch.zeros_like(ct)
    for dpt, s, e in B.levels:
        if dpt == 0:
            lay[s:e] = cost[s:e].argmin(1)
            continue
        _trace_level[(e - s,)](s, B.x, B.y, B.parent, slo, shi, RMA, BK, A1, A2, lay, l1, l2, ct, cm, nx, ny, margin,
                               L=L, ZK=zk, ZD=max(zk, 1), num_warps=1)
    return cost, slo, shi, lay, l1, l2, ct, cm


@triton.jit
def _path(i, PAR, X, Y, TYP, MID):
    """Node i's path to its parent p: (p, then per leg hz, line, a, b) as cugr._geometry."""
    p = tl.load(PAR + i)
    pp = tl.maximum(p, 0)
    px = tl.load(X + pp)
    py = tl.load(Y + pp)
    cx = tl.load(X + i)
    cy = tl.load(Y + i)
    t0 = tl.load(TYP + i) == 0
    mid = tl.load(MID + i)
    return (p, t0, tl.where(t0, py, px), tl.where(t0, px, py), mid, ~t0, mid, tl.where(t0, py, px),
            tl.where(t0, cy, cx), t0, tl.where(t0, cy, cx), mid, tl.where(t0, cx, cy))


@triton.jit
def _leg_add(DH, DV, hz, line, a, b, lay, w, nx, ny, FH, FV, BLOCK: tl.constexpr):
    lo = tl.minimum(a, b)
    hi = tl.maximum(a, b)
    if lo < hi:                                     # (the layer row's costs: to be recomputed)
        if hz:
            tl.store(FH + lay * ny + line, 1)
        else:
            tl.store(FV + lay * nx + line, 1)
    for s in range(lo, hi, BLOCK):
        o = s + tl.arange(0, BLOCK)
        m = o < hi
        if hz:
            tl.atomic_add(DH + ((lay * ny + line) * (nx - 1) + o), w, mask=m)
        else:
            tl.atomic_add(DV + ((lay * (ny - 1) + o) * nx + line), w, mask=m)


@triton.jit
def _leg_over(DH, DV, CH, CV, hz, line, a, b, lay, nx, ny, BLOCK: tl.constexpr):
    lo = tl.minimum(a, b)
    hi = tl.maximum(a, b)
    c = 0
    for s in range(lo, hi, BLOCK):
        o = s + tl.arange(0, BLOCK)
        m = o < hi
        if hz:
            q = (lay * ny + line) * (nx - 1) + o
            c += tl.sum((tl.load(DH + q, mask=m, other=0.0) > tl.load(CH + q, mask=m, other=0.0)).to(tl.int32))
        else:
            q = (lay * (ny - 1) + o) * nx + line
            c += tl.sum((tl.load(DV + q, mask=m, other=0.0) > tl.load(CV + q, mask=m, other=0.0)).to(tl.int32))
    return c


@triton.jit(do_not_specialize=['nx', 'ny'])
def _commit_k(IDX, PAR, X, Y, TYP, MID, L1, L2, L3, DH, DV, w, nx, ny, FH, FV, BLOCK: tl.constexpr):
    i = tl.load(IDX + tl.program_id(0))
    p, h1, n1, a1, b1, h2, n2, a2, b2, h3, n3, a3, b3 = _path(i, PAR, X, Y, TYP, MID)
    if p >= 0:
        _leg_add(DH, DV, h1, n1, a1, b1, tl.load(L1 + i), w, nx, ny, FH, FV, BLOCK)
        _leg_add(DH, DV, h2, n2, a2, b2, tl.load(L2 + i), w, nx, ny, FH, FV, BLOCK)
        _leg_add(DH, DV, h3, n3, a3, b3, tl.load(L3 + i), w, nx, ny, FH, FV, BLOCK)


@triton.jit(do_not_specialize=['nx', 'ny'])
def _over_k(IDX, OUT, PAR, X, Y, TYP, MID, L1, L2, L3, DH, DV, CH, CV, nx, ny, BLOCK: tl.constexpr):
    j = tl.program_id(0)
    i = tl.load(IDX + j)
    p, h1, n1, a1, b1, h2, n2, a2, b2, h3, n3, a3, b3 = _path(i, PAR, X, Y, TYP, MID)
    c = 0
    if p >= 0:
        c += _leg_over(DH, DV, CH, CV, h1, n1, a1, b1, tl.load(L1 + i), nx, ny, BLOCK)
        c += _leg_over(DH, DV, CH, CV, h2, n2, a2, b2, tl.load(L2 + i), nx, ny, BLOCK)
        c += _leg_over(DH, DV, CH, CV, h3, n3, a3, b3, tl.load(L3 + i), nx, ny, BLOCK)
    tl.store(OUT + j, c > 0)


def commit(G, T, sol, idx, sign):
    """cugr._commit: the demand of the paths of nodes idx (global, torch) added (sign 1) or removed (-1)."""
    if len(idx):
        _commit_k[(len(idx),)](idx, T['parent_t'], T['x_t'], T['y_t'], sol.typ, sol.mid, sol.l1, sol.l2, sol.l3,
                               G.dh, G.dv, float(sign), G.nx, G.ny, *_flags(G), BLOCK=32, num_warps=1)


def over(G, T, sol, idx):
    """Per node of idx (global, torch): its path has an edge used beyond capacity."""
    out = torch.zeros(len(idx), dtype=torch.bool, device=idx.device)
    if len(idx):
        _over_k[(len(idx),)](idx, out, T['parent_t'], T['x_t'], T['y_t'], sol.typ, sol.mid, sol.l1, sol.l2, sol.l3,
                             G.dh, G.dv, G.ch, G.cv, G.nx, G.ny, BLOCK=32, num_warps=1)
    return out


@triton.jit
def _logit(c, d, sh, ok, slope):
    """The logistic congestion cost of edges (capacity c, demand d) as _Grid3D.costs (fp32)."""
    return tl.where(ok, sh * tl.where(c < 1, 1.0, 1.0 / (1.0 + libdevice.exp(slope * (c - d)))), 0.0)


@triton.jit(do_not_specialize=['n', 'rows', 'stride_k', 'stride_r'])
def _cost_rows(C, D, H, E, P, SH, OK, F, full, wl, slope, pres, n, rows, stride_k, stride_r, BLOCK: tl.constexpr,
               PRES: tl.constexpr):
    """Per layer row (l, r) of n edges (edge k of row r at l * rows * n_r + r * stride_r + k * stride_k): the edge costs
    E (fp64, same layout) and their prefix P[l][r][0..n] (fp64); only the rows flagged in F unless full."""
    q = tl.program_id(0)
    if (full == 0) & (tl.load(F + q) == 0):
        return
    l = q // rows
    r = q % rows
    k = tl.arange(0, BLOCK)
    m = k < n
    q0 = l * rows * n + r * stride_r + k * stride_k
    c = tl.load(C + q0, mask=m, other=0.0)
    d = tl.load(D + q0, mask=m, other=0.0)
    h = tl.load(H + q0, mask=m, other=0.0)
    ok = tl.load(OK + l) != 0
    con = _logit(c, d, tl.load(SH + l), ok, slope)
    if PRES:
        con = con + tl.where(ok, pres * tl.maximum(d + 1 - c, 0.0), 0.0)
    e = ((wl + con) + h).to(tl.float64)
    e = tl.where(m, e, 0.0)
    tl.store(E + q0, e, mask=m)
    pb = (l * rows + r) * (n + 1)
    tl.store(P + pb + 1 + k, tl.cumsum(e, 0), mask=m)
    tl.store(P + pb, 0.0)


@triton.jit(do_not_specialize=['nx', 'ny'])
def _via_costs(CH, DH, CV, DV, SH, OKH, OKV, VC, FH, FV, full, slope, via_cost, via_area, nx, ny, L: tl.constexpr,
               BLOCK: tl.constexpr, SIDES: tl.constexpr):
    """Per gcell the via cost prefix up the layers VC[l][y][x] (fp32 sums, stored fp64) as _Grid3D.costs; only at
    gcells of a flagged row or column unless full."""
    g = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = g < nx * ny
    x = g % nx
    y = g // nx
    if full == 0:
        fl = tl.zeros([BLOCK], dtype=tl.int32)
        for l in tl.static_range(L):
            fl += tl.load(FH + l * ny + y, mask=m, other=0).to(tl.int32)
            fl += tl.load(FV + l * nx + x, mask=m, other=0).to(tl.int32)
        m = m & (fl > 0)
    hl = m & (x >= 1)
    hr = m & (x <= nx - 2)
    vd = m & (y >= 1)
    vu = m & (y <= ny - 2)
    nh = tl.maximum(hl.to(tl.float32) + hr.to(tl.float32), 1.0)
    nv = tl.maximum(vd.to(tl.float32) + vu.to(tl.float32), 1.0)
    acc = tl.zeros([BLOCK], dtype=tl.float32)
    tl.store(VC + g, acc.to(tl.float64), mask=m)
    prev = tl.zeros([BLOCK], dtype=tl.float32)
    for l in tl.static_range(L):
        side = tl.zeros([BLOCK], dtype=tl.float32)
        if SIDES:
            sh = tl.load(SH + l)
            okh = tl.load(OKH + l) != 0
            okv = tl.load(OKV + l) != 0
            if nx > 1:
                qa = (l * ny + y) * (nx - 1) + x - 1
                s = tl.where(hl, _logit(tl.load(CH + qa, mask=hl, other=0.0), tl.load(DH + qa, mask=hl, other=0.0),
                                        sh, okh, slope), 0.0)
                s += tl.where(hr, _logit(tl.load(CH + qa + 1, mask=hr, other=0.0),
                                         tl.load(DH + qa + 1, mask=hr, other=0.0), sh, okh, slope), 0.0)
                side = side + s / nh
            if ny > 1:
                qb = (l * (ny - 1) + y - 1) * nx + x
                s = tl.where(vd, _logit(tl.load(CV + qb, mask=vd, other=0.0), tl.load(DV + qb, mask=vd, other=0.0),
                                        sh, okv, slope), 0.0)
                s += tl.where(vu, _logit(tl.load(CV + qb + nx, mask=vu, other=0.0),
                                         tl.load(DV + qb + nx, mask=vu, other=0.0), sh, okv, slope), 0.0)
                side = side + s / nv
        if l > 0:
            acc = acc + (via_cost + via_area * (prev + side))
            tl.store(VC + l * nx * ny + g, acc.to(tl.float64), mask=m)
        prev = side


def _flags(G):
    """The per layer row (horizontal [L][ny], vertical [L][nx]) flags of demand changed since the last costs()."""
    if getattr(G, '_flag', None) is None:
        G._flag = (torch.zeros(G.L * G.ny, dtype=torch.int8, device=G.dev),
                   torch.zeros(G.L * G.nx, dtype=torch.int8, device=G.dev))
    return G._flag


def costs(G):
    """_Grid3D.costs on the GPU: sets G.eh, ev, PH, PV, VC; incremental (the rows whose demand changed) unless
    G.full_costs (set when history, the present-overflow weight or the whole demand change)."""
    L, nx, ny, dev = G.L, G.nx, G.ny, G.dev
    f64 = torch.float64
    pres = float(G.pres)
    if getattr(G, '_tri', None) is None:
        G._tri = dict(okh=G.okh.to(torch.int8), okv=G.okv.to(torch.int8), short=G.short.contiguous(), pres=None)
        G.eh = torch.zeros((L, ny, max(nx - 1, 0)), dtype=f64, device=dev)
        G.ev = torch.zeros((L, max(ny - 1, 0), nx), dtype=f64, device=dev)
        G.PH = torch.zeros((L, ny, nx), dtype=f64, device=dev)
        G.PV = torch.zeros((L, nx, ny), dtype=f64, device=dev)
        G.VC = torch.zeros((L, ny, nx), dtype=f64, device=dev)
        G.full_costs = True
    t = G._tri
    full = int(bool(G.full_costs) or t['pres'] != pres)
    FH, FV = _flags(G)
    if nx > 1:
        _cost_rows[(L * ny,)](G.ch, G.dh, G.hh, G.eh, G.PH, t['short'], t['okh'], FH, full, float(G.wl),
                              float(G.slope), pres, nx - 1, ny, 1, nx - 1, BLOCK=triton.next_power_of_2(nx),
                              PRES=bool(pres), num_warps=4)
    if ny > 1:
        _cost_rows[(L * nx,)](G.cv, G.dv, G.hv, G.ev, G.PV, t['short'], t['okv'], FV, full, float(G.wl),
                              float(G.slope), pres, ny - 1, nx, nx, 1, BLOCK=triton.next_power_of_2(ny),
                              PRES=bool(pres), num_warps=4)
    BLK = 256
    _via_costs[(triton.cdiv(nx * ny, BLK),)](G.ch, G.dh, G.cv, G.dv, t['short'], t['okh'], t['okv'], G.VC, FH, FV,
                                            full, float(G.slope), float(G.via_cost), float(G.via_area), nx, ny, L=L,
                                            BLOCK=BLK, SIDES=bool(G.via_area), num_warps=4)
    FH.zero_(); FV.zero_()
    t['pres'] = pres
    G.full_costs = False

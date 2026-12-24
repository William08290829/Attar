"""The DAG layer DP of attar.algo.instantgr (instantgr_dag.Dag.run) as Triton kernels: one launch per height of the
DAG, one program per node: per slot of the node its least alternative per layer and their range minima (summed),
the node's via stack span DP, then the L-shaped links of the edges up from it (it the child); one launch per height
for the traceback, one program per slot. The same recurrences and costs as the torch path in instantgr_dag.py
(the reference and the CPU path); its leg and candidate helpers are attar.algo.cugr_triton's. FLT (InstantGR 2.0's
flexible layer transition, attar.algo.instantgr_flt): each leg's cost from one layer to another, changing once at its
best candidate point, in the edge's program (InstantGR 2.0's edge precompute, fused)."""
import torch
import triton
import triton.language as tl

from .cugr_triton import _cand, _leg


@triton.jit
def _flt(PH, PV, VC, okh, okv, hz, line, a, b, W, nx, ny, lr, L: tl.constexpr, LP: tl.constexpr, DT: tl.constexpr):
    """Per candidate (rows of hz, line, a, b: (2, 1)) its leg's costs (2, LP, LP) from layer ls (at a) to la (at b),
    one change at most at a candidate point (instantgr_flt.edge_costs); W (2, LP): the leg on one layer."""
    INF = float('inf')
    k = tl.abs(b - a)
    d = tl.maximum(k // 20, 1)
    cnt = tl.maximum((k - 1) // d, 0)
    sg = tl.where(b >= a, 1, -1)
    lm = lr < L
    F = tl.full([2, LP, LP], INF, DT)
    for j in range(1, tl.max(tl.max(cnt, 1), 0) + 1):
        ok = cnt >= j
        p = tl.where(ok, a + sg * j * d, a)
        wa = _leg(PH, PV, okh, okv, hz, line, a, p, nx, ny, lr, L, DT)
        wb = _leg(PH, PV, okh, okv, hz, line, p, b, nx, ny, lr, L, DT)
        vx = tl.where(hz, p, line)
        vy = tl.where(hz, line, p)
        v = tl.load(VC + vy * nx + vx + lr * ny * nx, mask=lm, other=0.0).to(DT)
        c = wa[:, :, None] + wb[:, None, :] + tl.abs(v[:, None, :] - v[:, :, None])
        F = tl.minimum(F, tl.where(ok[:, :, None], c, INF))
    ar = tl.arange(0, LP)
    eye = (ar[:, None] == ar[None, :])[None, :, :]
    return tl.where(eye, W[:, :, None] + tl.zeros([2, LP, LP], DT), F)


@triton.jit(do_not_specialize=['s', 'nx', 'ny'])
def _dag_level(s, NODES, VC, PH, PV, okh, okv, X, Y, FL, FH, NPTR, NSLOT, SPTR, SEDGE, MC, SMC, SARG, COST, SLO, SHI,
               IPTR, IEDGE, EPAR, A1, A2, BK, FA1, FA2, nx, ny, L: tl.constexpr, LP: tl.constexpr, DT: tl.constexpr,
               FLT: tl.constexpr):
    i = tl.load(NODES + s + tl.program_id(0))
    INF = float('inf')
    ar = tl.arange(0, LP)
    lo = ar[:, None]
    hi = ar[None, :]
    lm = ar < L
    lm2 = (lo < L) & (hi < L)
    # 1. the slots: per layer the least alternative, its range minima into the sum
    S = tl.zeros([LP, LP], dtype=DT)
    for q in range(tl.load(NPTR + i), tl.load(NPTR + i + 1)):
        sl = tl.load(NSLOT + q)
        m = tl.full([LP], INF, DT)
        arg = tl.zeros([LP], dtype=tl.int32)
        for t in range(tl.load(SPTR + sl), tl.load(SPTR + sl + 1)):
            e = tl.load(SEDGE + t)
            v = tl.load(MC + e * L + ar, mask=lm, other=INF)
            upd = v < m
            m = tl.where(upd, v, m)
            arg = tl.where(upd, e.to(tl.int32), arg)
        tl.store(SMC + sl * L + ar, m, mask=lm)
        tl.store(SARG + sl * L + ar, arg, mask=lm)
        RM = tl.full([LP, LP], INF, DT)
        for l in tl.static_range(L):
            ml = tl.min(tl.where(ar == l, m, INF), 0)
            RM = tl.where((lo <= l) & (hi >= l), tl.minimum(RM, ml), RM)
        S += RM
    # 2. the node: per layer the least via stack span through it covering the pins' layers
    x = tl.load(X + i)
    y = tl.load(Y + i)
    vn = tl.load(VC + y * nx + x + ar * ny * nx, mask=lm, other=0.0).to(DT)
    fl = tl.load(FL + i)
    fh = tl.load(FH + i)
    tot = tl.where((lo <= hi) & (lo <= fl) & (hi >= fh) & lm2, vn[None, :] - vn[:, None] + S, INF)
    costv = tl.full([LP], INF, DT)
    for l in tl.static_range(L):
        v = tl.where((lo <= l) & (hi >= l), tot, INF)
        mr, ah = tl.min(v, 1, return_indices=True, return_indices_tie_break_left=True)
        mm, al = tl.min(mr, 0, return_indices=True, return_indices_tie_break_left=True)
        tl.store(COST + i * L + l, mm)
        tl.store(SLO + i * L + l, al.to(tl.int64))
        tl.store(SHI + i * L + l, tl.sum(tl.where(ar == al, ah, 0)).to(tl.int64))
        costv = tl.where(ar == l, mm, costv)
    # 3. the edges up from the node: their two L-shapes, per parent-side layer the lower
    kb = tl.arange(0, 2)
    lr = ar[None, :]
    for t in range(tl.load(IPTR + i), tl.load(IPTR + i + 1)):
        e = tl.load(IEDGE + t)
        p = tl.load(EPAR + e)
        px = tl.load(X + p)
        py = tl.load(Y + p)
        tt, mid, val = _cand(kb, px, py, x, y, nx, ny, 0, 0, 1)
        t0 = (tt == 0)[:, None]
        mid2 = mid[:, None]
        W1 = _leg(PH, PV, okh, okv, t0, tl.where(t0, py, px), tl.where(t0, px, py), mid2, nx, ny, lr, L, DT)
        W2 = _leg(PH, PV, okh, okv, ~t0, mid2, tl.where(t0, py, px), tl.where(t0, y, x), nx, ny, lr, L, DT)
        W3 = _leg(PH, PV, okh, okv, t0, tl.where(t0, y, x), mid2, tl.where(t0, x, y), nx, ny, lr, L, DT)
        b1 = VC + tl.where(t0, py, mid2) * nx + tl.where(t0, mid2, px)
        b2 = VC + tl.where(t0, y, mid2) * nx + tl.where(t0, mid2, x)
        lm_ = lr < L
        v1 = tl.load(b1 + lr * ny * nx, mask=lm_, other=0.0).to(DT)
        v2 = tl.load(b2 + lr * ny * nx, mask=lm_, other=0.0).to(DT)
        C3 = tl.where(lm_, W3 + costv[None, :], INF)
        B2, g2 = tl.min(tl.abs(v2[:, None, :] - v2[:, :, None]) + C3[:, None, :], 2, return_indices=True,
                        return_indices_tie_break_left=True)
        ka = (e * 2 + kb[:, None]) * L + lr
        if FLT:
            F2 = _flt(PH, PV, VC, okh, okv, ~t0, mid2, tl.where(t0, py, px), tl.where(t0, y, x), W2, nx, ny, lr, L,
                      LP, DT)
            C2, h2 = tl.min(F2 + B2[:, None, :], 2, return_indices=True, return_indices_tie_break_left=True)
            C2 = tl.where(lm_, C2, INF)
            tl.store(FA2 + ka, h2.to(tl.uint8), mask=lm_)
        else:
            C2 = tl.where(lm_, W2 + B2, INF)
        B1, g1 = tl.min(tl.abs(v1[:, None, :] - v1[:, :, None]) + C2[:, None, :], 2, return_indices=True,
                        return_indices_tie_break_left=True)
        if FLT:
            F1 = _flt(PH, PV, VC, okh, okv, t0, tl.where(t0, py, px), tl.where(t0, px, py), mid2, W1, nx, ny, lr, L,
                      LP, DT)
            C1, h1 = tl.min(F1 + B1[:, None, :], 2, return_indices=True, return_indices_tie_break_left=True)
            link = tl.where(val[:, None] & lm_, C1, INF)
            tl.store(FA1 + ka, h1.to(tl.uint8), mask=lm_)
        else:
            link = tl.where(val[:, None] & lm_, W1 + B1, INF)
        tl.store(A1 + ka, g1.to(tl.uint8), mask=lm_)
        tl.store(A2 + ka, g2.to(tl.uint8), mask=lm_)
        cm, ck = tl.min(link, 0, return_indices=True, return_indices_tie_break_left=True)
        tl.store(MC + e * L + ar, cm, mask=lm)
        tl.store(BK + e * L + ar, ck.to(tl.uint8), mask=lm)


@triton.jit(do_not_specialize=['s', 'nx', 'ny'])
def _dag_trace(s, SLOTS, SPAR, PICK, PARO, LAY, SLO, SHI, SMC, SARG, BK, A1, A2, FA1, FA2, ECH, X, Y, L1, L2, F1, F2,
               CT, CM, nx, ny, L: tl.constexpr, LP: tl.constexpr, DT: tl.constexpr, FLT: tl.constexpr):
    sl = tl.load(SLOTS + s + tl.program_id(0))
    p = tl.load(SPAR + sl)
    if tl.load(PICK + p) != 0:
        INF = float('inf')
        ar = tl.arange(0, LP)
        pl = tl.load(LAY + p)
        plo = tl.load(SLO + p * L + pl)
        phi = tl.load(SHI + p * L + pl)
        m = tl.load(SMC + sl * L + ar, mask=ar < L, other=INF)
        v = tl.where((ar >= plo) & (ar <= phi), m, INF)
        _, x1 = tl.min(v, 0, return_indices=True, return_indices_tie_break_left=True)
        e = tl.load(SARG + sl * L + x1)
        k = tl.load(BK + e * L + x1).to(tl.int32)
        if FLT:
            y1 = tl.load(FA1 + (e * 2 + k) * L + x1).to(tl.int64)
        else:
            y1 = x1.to(tl.int64)
        x2 = tl.load(A1 + (e * 2 + k) * L + y1).to(tl.int64)
        if FLT:
            y2 = tl.load(FA2 + (e * 2 + k) * L + x2).to(tl.int64)
        else:
            y2 = x2
        x3 = tl.load(A2 + (e * 2 + k) * L + y2).to(tl.int64)
        ch = tl.load(ECH + e)
        t, mid, _ = _cand(k, tl.load(X + p), tl.load(Y + p), tl.load(X + ch), tl.load(Y + ch), nx, ny, 0, 0, 1)
        tl.store(PICK + ch, 1)
        tl.store(PARO + ch, p)
        tl.store(LAY + ch, x3)
        tl.store(L1 + ch, x1.to(tl.int64))
        tl.store(L2 + ch, x2)
        tl.store(F1 + ch, y1)
        tl.store(F2 + ch, y2)
        tl.store(CT + ch, t.to(tl.int64))
        tl.store(CM + ch, mid.to(tl.int64))


def _csr(key, n):
    """Items grouped by key (0..n-1): (pointers [n + 1], items)."""
    o = torch.argsort(key, stable=True)
    ptr = torch.zeros(n + 1, dtype=torch.long, device=key.device)
    ptr[1:] = torch.cumsum(torch.bincount(key, minlength=n), 0)
    return ptr, o


class DagRun:
    """The DP of a DAG (D: an instantgr_dag.Dag) on the GPU, batch by batch: batch (per DAG node its batch, 0..nb-1;
    default: one) splits it into nets routed one batch after another (route(b, G): DP, traceback and, with commit,
    the picked paths' demand into G), all on the device without a host sync (the batches' level lists made once).
    fp32: the DP's sums and minima in single precision (the edge cost prefixes stay double), else double as the
    torch path (instantgr_dag.Dag.run). flt: InstantGR 2.0's flexible layer transition (as Dag.run's); the picked
    links' change points are then found after each batch's traceback, from the same costs, and its commit puts each
    leg's demand on its two layers."""

    def __init__(self, D, batch=None, nb=1, fp32=True, flt=False):
        dev, L, N = D.dev, D.L, D.N
        self.D, self.dev, self.L, self.N, self.flt = D, dev, L, N, flt
        self.LP = max(2, triton.next_power_of_2(L))
        self.dt = dt = torch.float32 if fp32 else torch.float64
        self.DT = tl.float32 if fp32 else tl.float64
        S_n, E_n = len(D.slot_par), len(D.e_slot)
        self.X, self.Y = D.X.long().contiguous(), D.Y.long().contiguous()
        self.FL, self.FH = D.FL.long().contiguous(), D.FH.long().contiguous()
        self.spar = D.slot_par.long().contiguous()
        self.epar = self.spar[D.e_slot].contiguous()
        self.ech = D.e_child.long().contiguous()
        self.nptr, self.nslot = _csr(self.spar, N)
        self.sptr, self.sedge = _csr(D.e_slot, S_n)
        self.iptr, self.iedge = _csr(self.ech, N)
        bat = torch.zeros(N, dtype=torch.long, device=dev) if batch is None else batch.long()
        h = D.h
        Hm = (int(h.max()) + 1) if N else 1
        self.Hm = Hm
        # per (batch, height) its nodes, and the slots of its nodes; per batch its roots
        key = bat * Hm + h
        self.oh = torch.argsort(key, stable=True)
        rng = torch.arange(nb * Hm + 1, device=dev)
        self.hb = torch.searchsorted(key[self.oh], rng).tolist()
        sk = key[self.spar]
        self.os = torch.argsort(sk, stable=True)
        self.sb = torch.searchsorted(sk[self.os], rng).tolist()
        rb = bat[D.roots]
        o = torch.argsort(rb, stable=True)
        self.ro = D.roots[o]
        self.rb = torch.searchsorted(rb[o], torch.arange(nb + 1, device=dev)).tolist()
        hm = torch.full((nb,), -1, dtype=torch.long, device=dev).scatter_reduce(0, bat, h, 'amax')
        self.hmax = hm.tolist()
        self.cost = torch.full((N, L), float('inf'), dtype=dt, device=dev)
        self.slo = torch.zeros((N, L), dtype=torch.long, device=dev); self.shi = torch.zeros_like(self.slo)
        self.MC = torch.empty((E_n, L), dtype=dt, device=dev)
        self.SMC = torch.empty((S_n, L), dtype=dt, device=dev)
        self.SARG = torch.empty((S_n, L), dtype=torch.int32, device=dev)
        self.BK = torch.empty((E_n, L), dtype=torch.uint8, device=dev)
        self.A1 = torch.empty((E_n, 2, L), dtype=torch.uint8, device=dev); self.A2 = torch.empty_like(self.A1)
        if flt:
            self.FA1 = torch.empty_like(self.A1); self.FA2 = torch.empty_like(self.A1)
        else:
            self.FA1 = self.FA2 = self.A1                   # (unused)
        self.picked = torch.zeros(N, dtype=torch.int8, device=dev)
        self.par = torch.full((N,), -1, dtype=torch.long, device=dev)
        self.lay = torch.zeros(N, dtype=torch.long, device=dev)
        self.l1 = torch.zeros(N, dtype=torch.long, device=dev); self.l2 = torch.zeros_like(self.l1)
        self.f1 = torch.zeros_like(self.l1); self.f2 = torch.zeros_like(self.l1)
        self.p1 = torch.zeros_like(self.l1); self.p2 = torch.zeros_like(self.l1)
        self.ctyp = torch.zeros(N, dtype=torch.long, device=dev); self.cmid = torch.zeros_like(self.ctyp)

    def route(self, b, G, commit=False):
        """Batch b against G's present costs: the DP, its traceback, and with commit the picked paths' demand."""
        L, LP, DT, Hm = self.L, self.LP, self.DT, self.Hm
        okh = G.okh.to(torch.int8); okv = G.okv.to(torch.int8)
        PH, PV, VC = G.PH.contiguous(), G.PV.contiguous(), G.VC.contiguous()
        nx, ny = G.nx, G.ny
        hb, sb = self.hb, self.sb
        for H in range(self.hmax[b] + 1):
            a, e = hb[b * Hm + H], hb[b * Hm + H + 1]
            if e > a:
                _dag_level[(e - a,)](a, self.oh, VC, PH, PV, okh, okv, self.X, self.Y, self.FL, self.FH, self.nptr,
                                     self.nslot, self.sptr, self.sedge, self.MC, self.SMC, self.SARG, self.cost,
                                     self.slo, self.shi, self.iptr, self.iedge, self.epar, self.A1, self.A2, self.BK,
                                     self.FA1, self.FA2, nx, ny, L=L, LP=LP, DT=DT, FLT=self.flt, num_warps=1)
        rt = self.ro[self.rb[b]:self.rb[b + 1]]
        self.picked[rt] = 1
        self.lay[rt] = self.cost[rt].argmin(1)
        for H in range(self.hmax[b], -1, -1):
            a, e = sb[b * Hm + H], sb[b * Hm + H + 1]
            if e > a:
                _dag_trace[(e - a,)](a, self.os, self.spar, self.picked, self.par, self.lay, self.slo, self.shi,
                                     self.SMC, self.SARG, self.BK, self.A1, self.A2, self.FA1, self.FA2, self.ech,
                                     self.X, self.Y, self.l1, self.l2, self.f1, self.f2, self.ctyp, self.cmid, nx, ny,
                                     L=L, LP=LP, DT=DT, FLT=self.flt, num_warps=1)
        idx = self.oh[hb[b * Hm]:hb[(b + 1) * Hm]]
        chg = None
        if self.flt:                # the batch's links that change a layer: their change points
            c = idx[(self.picked[idx] != 0) & (self.par[idx] >= 0)
                    & ((self.f1[idx] != self.l1[idx]) | (self.f2[idx] != self.l2[idx]))]
            if len(c):
                from .instantgr_flt import change_points
                p = self.par[c]
                self.p1[c], self.p2[c] = change_points(G, self.X[p], self.Y[p], self.X[c], self.Y[c], self.ctyp[c],
                                                       self.cmid[c], self.l1[c], self.f1[c], self.l2[c], self.f2[c])
                chg = c
        if commit:
            from .cugr_triton import commit as _commit
            if chg is not None:     # (the links with a change by their pieces; the others as they are)
                keep = torch.ones(self.N, dtype=torch.bool, device=self.dev)
                keep[chg] = False
                idx = idx[keep[idx]]
            _commit(G, {'parent_t': self.par, 'x_t': self.X, 'y_t': self.Y},
                    _Paths(self.ctyp, self.cmid, self.l1, self.l2, self.lay), idx, 1)
            if chg is not None:
                from .instantgr_flt import commit as flt_commit
                c, p = chg, self.par[chg]
                flt_commit(G, self.X[p], self.Y[p], self.X[c], self.Y[c], self.ctyp[c], self.cmid[c], self.l1[c],
                           self.f1[c], self.l2[c], self.f2[c], self.lay[c], self.p1[c], self.p2[c])

    def result(self):
        """As Dag.run's, over all the batches routed."""
        if bool(torch.isinf(self.cost[self.D.roots].min(1).values).any()):
            raise RuntimeError('instantgr: a net has no finite-cost route (no routing layer of a direction?)')
        ar = torch.arange(self.N, device=self.dev)
        lay = self.lay
        return {'picked': self.picked.bool(), 'parent': self.par, 'lay': lay, 'slo': self.slo[ar, lay],
                'shi': self.shi[ar, lay], 'l1': self.l1, 'l2': self.l2, 'typ': self.ctyp, 'mid': self.cmid,
                'cost': self.cost[ar, lay].double(), 'f1': self.f1 if self.flt else self.l1,
                'f2': self.f2 if self.flt else self.l2, 'p1': self.p1, 'p2': self.p2}


class _Paths:
    """The picked links as cugr's solution fields (for cugr_triton.commit)."""

    def __init__(self, typ, mid, l1, l2, l3):
        self.typ, self.mid, self.l1, self.l2, self.l3 = typ, mid, l1, l2, l3


def run(D, G, fp32=True, flt=False):
    """Dag.run on the GPU (D: an instantgr_dag.Dag; one batch)."""
    R = DagRun(D, fp32=fp32, flt=flt)
    R.route(0, G)
    return R.result()

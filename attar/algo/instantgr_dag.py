"""The DAG stage of attar.algo.instantgr: CUGR 2.0's routing DAG with trunk detours (PatternRoute::constructDetours)
as InstantGR builds it (generate_detours), and the layer DP over it, for all the nets of a batch at once.

Regions (InstantGR's congestion regions, CUGR 2.0's scaffolds), per direction (0: horizontal trunks, shifted along y;
1: vertical, shifted along x), on each net's tree (its root never in one): a straight tree edge of that direction over
the congestion view links its two ends into one region; an L-shaped edge with a congested leg makes its two ends
regions of their own (a vertical leg first: then only direction 1). A region's stems: the cross coordinate of its pins
and of the tree nodes next to it outside it (its parent, the children of its nodes); its trunk: the range of its nodes
and those neighbors along the direction. Its shifts: the positions of its line where the stems grow by at most
ratio x the trunk's length (InstantGR: 0.15), about `tracks` of them (InstantGR: 9) at a common step.

The DAG: the tree, plus per region and shift a copy of the region's nodes on the shifted line (a pin node's copy is a
Steiner point with one more child: a leaf at the pin, shared by all copies of that pin); a copy's children are the
copies of its children in the region, else the original children (shared). Each tree node's link to its parent is a
slot whose alternatives are the node itself and, when it tops a region, that region's copies of it. The DP (CUGR's,
as attar.algo.cugr's over a tree: the via stack span [lo, hi] per node, each slot's range minima over the layers of
its link) takes per slot and layer the cheapest alternative; the traceback picks per slot one alternative: the nodes
picked are the net's new tree (a tree: alternatives of a slot exclude each other).
"""
import torch

from .cugr import _TRITON_DP, INF, _candidates, _geometry


def _jump(up):
    """Per node the end of its chain of up pointers (up[v] == v at an end)."""
    while True:
        nxt = up[up]
        if torch.equal(nxt, up):
            return up
        up = nxt


def _change_points(G, X, Y, r):
    """The change points p1, p2 of the picked links (as Dag.run's result r; the links' first coordinate where no
    layer changes)."""
    p1 = torch.zeros_like(r['l1']); p2 = torch.zeros_like(p1)
    c = torch.nonzero(r['picked'] & (r['parent'] >= 0) & ((r['f1'] != r['l1']) | (r['f2'] != r['l2']))).flatten()
    if len(c):
        from .instantgr_flt import change_points
        p = r['parent'][c]
        p1[c], p2[c] = change_points(G, X[p], Y[p], X[c], Y[c], r['typ'][c], r['mid'][c], r['l1'][c], r['f1'][c],
                                     r['l2'][c], r['f2'][c])
    return p1, p2


def _segsum(idx, val, n):
    return torch.zeros(n, dtype=val.dtype, device=val.device).index_add_(0, idx, val)


class Dag:
    """The DAG of a batch of trees (nodes: whole trees; x, y, fl, fh, parent (local, -1 at roots) as tensors) and the
    regions of the congestion view (CPH [ny][nx], CPV [nx][ny]: its prefix counts along rows / columns)."""

    def __init__(self, x, y, fl, fh, parent, CPH, CPV, nx, ny, L, ratio=0.15, tracks=9):
        dev = x.device
        self.dev, self.L = dev, L
        n = len(x)
        nr = parent >= 0
        c = torch.nonzero(nr).flatten()
        p = parent[c]
        root = ~nr
        pin = fl <= fh
        # congestion of an edge's legs: horizontal at rows p.y / c.y between the x's, vertical at columns p.x / c.x
        xa, xb = torch.minimum(x[p], x[c]), torch.maximum(x[p], x[c])
        ya, yb = torch.minimum(y[p], y[c]), torch.maximum(y[p], y[c])

        def hcon(row):
            return CPH[row, xb] > CPH[row, xa]

        def vcon(col):
            return CPV[col, yb] > CPV[col, ya]
        sh, sv = y[p] == y[c], x[p] == x[c]
        diag = ~sh & ~sv
        dv = diag & (vcon(x[p]) | vcon(x[c]))
        dh = diag & ~dv & (hcon(y[p]) | hcon(y[c]))
        link = [sh & ~sv & hcon(y[p]), sv & ~sh & vcon(x[p])]
        seed = [dh, dv]
        self.reg = []                       # per direction: per node its region (-1: none), regions numbered
        R = []
        for d in range(2):
            mem = torch.zeros(n, dtype=torch.bool, device=dev)
            mem[c[link[d] | seed[d]]] = True
            mem[p[(link[d] & ~root[p]) | seed[d]]] = True
            mem &= ~root
            up = torch.arange(n, device=dev)
            lk = link[d] & ~root[p]
            up[c[lk]] = p[lk]
            top = torch.where(mem, _jump(up), -1)
            tops = torch.unique(top[mem])
            rid = torch.full((n,), -1, dtype=torch.long, device=dev)
            rid[mem] = torch.searchsorted(tops, top[mem])
            self.reg.append(rid)
            R.append(tops)
        nH = len(R[0])
        self.nR = nR = nH + len(R[1])
        greg = [self.reg[0], torch.where(self.reg[1] >= 0, self.reg[1] + nH, -1)]
        self.greg = greg
        rdir = torch.cat([torch.zeros(nH, dtype=torch.long, device=dev),
                          torch.ones(nR - nH, dtype=torch.long, device=dev)])
        rtop = torch.cat(R)
        self.rdir, self.rtop = rdir, rtop
        if not nR:
            self.ncopy = 0
            self._build(n, x, y, fl, fh, parent, nx, ny)
            return
        # stems and trunk ranges
        along = [x, y]; perp = [y, x]
        big = 1 << 40
        lo = torch.full((nR,), big, dtype=torch.long, device=dev); hi = torch.full((nR,), -big, dtype=torch.long, device=dev)
        s_r, s_v = [], []
        for d in range(2):
            m = greg[d] >= 0
            lo.scatter_reduce_(0, greg[d][m], along[d][m], 'amin'); hi.scatter_reduce_(0, greg[d][m], along[d][m], 'amax')
            mp = m & pin
            s_r.append(greg[d][mp]); s_v.append(perp[d][mp])
            rp, rc = greg[d][p], greg[d][c]
            dif = rp != rc
            for a, b, ra in ((p, c, rp), (c, p, rc)):           # a in a region, b its neighbor outside it
                mm = dif & (ra >= 0)
                s_r.append(ra[mm]); s_v.append(perp[d][b[mm]])
                lo.scatter_reduce_(0, ra[mm], along[d][b[mm]], 'amin')
                hi.scatter_reduce_(0, ra[mm], along[d][b[mm]], 'amax')
        s_r, s_v = torch.cat(s_r), torch.cat(s_v)
        p0 = torch.where(rdir == 0, y[rtop], x[rtop])
        size = torch.where(rdir == 0, ny, nx)
        disp = lambda q: _segsum(s_r, (s_v - q[s_r]).abs(), nR)  # noqa: E731
        lim = disp(p0) + (ratio * (hi - lo).double()).long()
        lo_ok, lo_bad = p0.clone(), torch.full_like(p0, -1)
        hi_ok, hi_bad = p0.clone(), size.clone()
        for _ in range(int(max(nx, ny)).bit_length() + 1):
            mid = (lo_ok + lo_bad + 1) // 2
            f = disp(mid) <= lim
            go = lo_ok - lo_bad > 1
            lo_ok = torch.where(go & f, mid, lo_ok); lo_bad = torch.where(go & ~f, mid, lo_bad)
            mid = (hi_ok + hi_bad) // 2
            f = disp(mid) <= lim
            go = hi_bad - hi_ok > 1
            hi_ok = torch.where(go & f, mid, hi_ok); hi_bad = torch.where(go & ~f, mid, hi_bad)
        A, B = p0 - lo_ok, hi_ok - p0
        # the step: the least with A // (step + 1) + B // (step + 1) < tracks (InstantGR's loop), by bisection
        s_lo, s_hi = torch.ones_like(A), A + B + 1                 # f(s_hi) = 0 < tracks
        f = lambda s: A // (s + 1) + B // (s + 1)  # noqa: E731
        s_hi = torch.where(f(s_lo) < tracks, s_lo, s_hi)
        for _ in range(int(max(nx, ny)).bit_length() + 1):
            mid = (s_lo + s_hi) // 2
            ok = f(mid) < tracks
            s_hi = torch.where(ok & (mid < s_hi), mid, s_hi)
            s_lo = torch.where(~ok & (mid + 1 > s_lo), mid + 1, s_lo)
        step = s_hi
        # per side at most A // step < tracks (step + 1) / step <= 2 tracks shifts
        kk = torch.arange(1, 2 * tracks + 1, device=dev)
        offs = torch.cat([-kk.flip(0), kk])                         # (K,)
        nlo, nhi = A // step, B // step
        valid = ((offs[None] < 0) & (-offs[None] <= nlo[:, None])) | ((offs[None] > 0) & (offs[None] <= nhi[:, None]))
        pos = p0[:, None] + offs[None] * step[:, None]
        self.rlo, self.rhi, self.rp0 = lo, hi, p0
        # copies: per (region, shift) its members
        rr, kk_ = torch.nonzero(valid, as_tuple=True)              # (region, shift slot) pairs
        nshift = len(rr)
        mem_v, mem_r = [], []
        for d in range(2):
            m = torch.nonzero(greg[d] >= 0).flatten()
            mem_v.append(m); mem_r.append(greg[d][m])
        mem_v, mem_r = torch.cat(mem_v), torch.cat(mem_r)
        o = torch.argsort(mem_r, stable=True)
        mem_v, mem_r = mem_v[o], mem_r[o]
        cnt = torch.bincount(mem_r, minlength=nR)
        mptr = torch.cumsum(cnt, 0) - cnt
        per = cnt[rr]
        cs = torch.repeat_interleave(torch.arange(nshift, device=dev), per)     # copy -> (region, shift) pair
        j = torch.arange(len(cs), device=dev) - torch.repeat_interleave(torch.cumsum(per, 0) - per, per)
        cv = mem_v[mptr[rr[cs]] + j]                                # copy -> original node
        cr = rr[cs]
        cp = pos[rr, kk_][cs]
        self.ncopy = nc = len(cv)
        # copy index lookup: (shift pair, original node) -> copy, by sorting keys
        ck = cs * n + cv
        co = torch.argsort(ck)
        cks = ck[co]
        # dup leaves: one per pin member
        pm = torch.unique(cv[pin[cv]])
        nd = len(pm)
        cx = torch.where(rdir[cr] == 1, cp, x[cv]); cy = torch.where(rdir[cr] == 0, cp, y[cv])
        N = n + nc + nd
        X = torch.cat([x, cx, x[pm]]); Y = torch.cat([y, cy, y[pm]])
        FL = torch.cat([fl, torch.full((nc,), L - 1, dtype=fl.dtype, device=dev), fl[pm]])
        FH = torch.cat([fh, torch.zeros(nc, dtype=fh.dtype, device=dev), fh[pm]])
        # slots and their alternatives (edge: slot, child); slot parent
        # original slots: one per non-root node c (slot id = c's index in `c`)
        slot_par = [p]
        e_slot, e_child = [torch.arange(len(c), device=dev)], [c]
        sid = torch.full((n,), -1, dtype=torch.long, device=dev)
        sid[c] = torch.arange(len(c), device=dev)
        top_copy = torch.nonzero(cv == rtop[cr]).flatten()          # copies of a region's top: alternatives of its slot
        e_slot.append(sid[cv[top_copy]]); e_child.append(n + top_copy)
        ns = len(c)
        # copy slots: per copy and child of its original
        ccnt = torch.bincount(p, minlength=n)
        cptr = torch.cumsum(ccnt, 0) - ccnt
        och = c[torch.argsort(p, stable=True)]                     # children grouped by parent
        per = ccnt[cv]
        q = torch.repeat_interleave(torch.arange(nc, device=dev), per)          # slot -> copy
        jj = torch.arange(len(q), device=dev) - torch.repeat_interleave(torch.cumsum(per, 0) - per, per)
        ch = och[cptr[cv[q]] + jj]                                  # the original child
        inreg = greg[0][ch].eq(cr[q]) | greg[1][ch].eq(cr[q])
        key = cs[q] * n + ch
        jx = torch.searchsorted(cks, key).clamp(max=max(len(cks) - 1, 0))
        alt = torch.where(inreg, n + co[jx], ch)
        slot_par.append(n + q)
        e_slot.append(ns + torch.arange(len(q), device=dev)); e_child.append(alt)
        ns += len(q)
        # dup slots: per copy of a pin node
        qp = torch.nonzero(pin[cv]).flatten()
        slot_par.append(n + qp)
        e_slot.append(ns + torch.arange(len(qp), device=dev))
        e_child.append(n + nc + torch.searchsorted(pm, cv[qp]))
        ns += len(qp)
        self.slot_par = torch.cat(slot_par)
        self.e_slot, self.e_child = torch.cat(e_slot), torch.cat(e_child)
        self.orig = torch.cat([torch.arange(n, device=dev), cv, pm])   # per DAG node its tree node
        self.N, self.n = N, n
        self.X, self.Y, self.FL, self.FH = X, Y, FL, FH
        self.roots = torch.nonzero(root).flatten()
        self.nshift, self.ndup = nshift, nd
        self._heights()

    def _build(self, n, x, y, fl, fh, parent, nx, ny):
        """The DAG of trees without regions: the trees themselves."""
        dev = x.device
        c = torch.nonzero(parent >= 0).flatten()
        self.slot_par = parent[c]
        self.e_slot, self.e_child = torch.arange(len(c), device=dev), c
        self.orig = torch.arange(n, device=dev)
        self.N, self.n = n, n
        self.X, self.Y, self.FL, self.FH = x, y, fl, fh
        self.roots = torch.nonzero(parent < 0).flatten()
        self.nshift = self.ndup = 0
        self._heights()

    def _heights(self):
        """Per DAG node its height (0 at leaves; above every alternative of each of its slots)."""
        h = torch.zeros(self.N, dtype=torch.long, device=self.dev)
        par = self.slot_par[self.e_slot]
        while True:
            nh = h.scatter_reduce(0, par, h[self.e_child] + 1, 'amax')
            if torch.equal(nh, h):
                break
            h = nh
        self.h = h

    def run(self, G, chunk=1 << 24, triton=None, fp32=True, flt=False):
        """The DP and its traceback. Returns per DAG node: picked (bool), its parent in the picked tree (-1 at roots),
        layer, span (slo, shi), the link to its parent: candidate type, middle, layers l1, l2; and cost (the least
        below it, at its layer). triton: the Triton kernels (attar.algo.instantgr_triton; default: on CUDA), whose
        sums and minima are single precision when fp32; else this torch path (double). flt: InstantGR 2.0's flexible
        layer transition (attar.algo.instantgr_flt): each of a link's two legs may change its layer once, from l1 to
        f1 (the first leg, l1 at the parent) and from l2 to f2 (the second), at p1 / p2 (also returned; f1 == l1,
        f2 == l2 where a leg keeps its layer)."""
        if triton is None:
            triton = self.dev.type == 'cuda' and _TRITON_DP
        if triton:
            from . import instantgr_triton
            return instantgr_triton.run(self, G, fp32, flt)
        dev, L, N = self.dev, self.L, self.N
        X, Y, FL, FH = self.X, self.Y, self.FL, self.FH
        S_n = len(self.slot_par)
        E_n = len(self.e_slot)
        hmax = int(self.h.max()) if N else -1
        cost = torch.full((N, L), INF, dtype=torch.float64, device=dev)
        slo = torch.zeros(N, L, dtype=torch.long, device=dev); shi = torch.zeros_like(slo)
        Ssum = torch.zeros(N, L, L, dtype=torch.float64, device=dev)
        smc = torch.full((S_n, L), INF, dtype=torch.float64, device=dev)          # per slot and layer: best link
        sarg = torch.zeros(S_n, L, dtype=torch.long, device=dev)                  # its alternative
        RMa = torch.zeros(S_n, L, L, dtype=torch.uint8, device=dev)
        epar = self.slot_par[self.e_slot]
        px, py = X[epar], Y[epar]
        cx, cy = X[self.e_child], Y[self.e_child]
        typ, mid, val = _candidates(px, py, cx, cy, G.nx, G.ny, 0, 0)
        K = typ.shape[1]
        bk = torch.zeros(E_n, L, dtype=torch.long, device=dev)
        a1 = torch.zeros(E_n, K, L, dtype=torch.uint8, device=dev); a2 = torch.zeros_like(a1)
        fa1 = torch.zeros_like(a1); fa2 = torch.zeros_like(a1)     # (flt: the far layer of each leg per near layer)
        if flt:
            from .instantgr_flt import edge_costs
        Vn = G.vias(X, Y)
        ar = torch.arange(L, device=dev)
        le = ar[:, None] <= ar[None, :]
        # level lists
        oh = torch.argsort(self.h, stable=True)
        hb = torch.searchsorted(self.h[oh], torch.arange(hmax + 2, device=dev)).tolist()
        sh_ = self.h[self.slot_par]
        os_ = torch.argsort(sh_, stable=True)
        sb = torch.searchsorted(sh_[os_], torch.arange(hmax + 2, device=dev)).tolist()
        eh = self.h[self.e_child]
        oe = torch.argsort(eh, stable=True)
        eb = torch.searchsorted(eh[oe], torch.arange(hmax + 2, device=dev)).tolist()
        step = max(1, chunk // (K * L * L))
        for H in range(hmax + 1):
            # 1. the slots of the nodes at this height: range minima of their best links, into the nodes' sums
            Sl = os_[sb[H]:sb[H + 1]]
            if len(Sl):
                Mc = smc[Sl]
                RM = torch.full((len(Sl), L, L), INF, dtype=torch.float64, device=dev)
                for lo in range(L):
                    cm, ca = torch.cummin(Mc[:, lo:], 1)
                    RM[:, lo, lo:] = cm
                    RMa[Sl, lo, lo:] = (ca + lo).to(torch.uint8)
                Ssum.index_add_(0, self.slot_par[Sl], RM)
            # 2. the nodes: via stack spans covering their pins' layers
            I = oh[hb[H]:hb[H + 1]]
            if len(I):
                tot = Vn[I, None, :] - Vn[I, :, None] + Ssum[I]
                okm = le[None] & (ar[None, :, None] <= FL[I, None, None]) & (ar[None, None, :] >= FH[I, None, None])
                tot = torch.where(okm, tot, INF)
                r, ra = torch.cummin(tot.flip(-1), -1)
                r = r.flip(-1); ra = (L - 1) - ra.flip(-1)
                r = torch.where(le[None], r, INF)
                cc, la = r.min(1)
                cost[I] = cc; slo[I] = la; shi[I] = ra.gather(1, la[:, None, :]).squeeze(1)
            # 3. the links to these nodes: per candidate path, its legs and bends; per slot the best per layer
            Eall = oe[eb[H]:eb[H + 1]]
            for c0 in range(0, len(Eall), step):
                J = Eall[c0:c0 + step]
                m = len(J)
                rep = lambda v: v[J, None].expand(m, K).reshape(-1)  # noqa: E731
                legs, bends = _geometry(rep(px), rep(py), rep(cx), rep(cy), typ[J].reshape(-1), mid[J].reshape(-1))
                W = [G.leg(*lg) for lg in legs]
                V1, V2 = G.vias(*bends[0]), G.vias(*bends[1])
                A3 = W[2] + cost[self.e_child[J]][:, None, :].expand(m, K, L).reshape(-1, L)
                B2, g2 = ((V2[:, None, :] - V2[:, :, None]).abs() + A3[:, None, :]).min(2)
                if flt:
                    A2, h2 = (edge_costs(G, *legs[1]) + B2[:, None, :]).min(2)
                    fa2[J] = h2.view(m, K, L).to(torch.uint8)
                else:
                    A2 = W[1] + B2
                B1, g1 = ((V1[:, None, :] - V1[:, :, None]).abs() + A2[:, None, :]).min(2)
                if flt:
                    lnk, h1 = (edge_costs(G, *legs[0]) + B1[:, None, :]).min(2)
                    fa1[J] = h1.view(m, K, L).to(torch.uint8)
                    lnk = lnk.view(m, K, L)
                else:
                    lnk = (W[0] + B1).view(m, K, L)
                lnk = torch.where(val[J][:, :, None], lnk, INF)
                Mc, kq = lnk.min(1)
                bk[J] = kq
                a1[J] = g1.view(m, K, L).to(torch.uint8); a2[J] = g2.view(m, K, L).to(torch.uint8)
                s = self.e_slot[J]
                new = smc.scatter_reduce(0, s[:, None].expand(m, L), Mc, 'amin', include_self=True)
                hit = (Mc == new[s]) & (Mc < smc[s])
                smc = new
                ii, ll = torch.nonzero(hit, as_tuple=True)
                sarg[s[ii], ll] = J[ii]
        # traceback, from the roots down by height
        picked = torch.zeros(N, dtype=torch.bool, device=dev)
        par = torch.full((N,), -1, dtype=torch.long, device=dev)
        lay = torch.zeros(N, dtype=torch.long, device=dev)
        l1 = torch.zeros(N, dtype=torch.long, device=dev); l2 = torch.zeros_like(l1)
        f1 = torch.zeros_like(l1); f2 = torch.zeros_like(l1)
        ctyp = torch.zeros(N, dtype=torch.long, device=dev); cmid = torch.zeros_like(ctyp)
        rt = self.roots
        if bool(torch.isinf(cost[rt].min(1).values).any()):
            raise RuntimeError('instantgr: a net has no finite-cost route (no routing layer of a direction?)')
        picked[rt] = True
        lay[rt] = cost[rt].argmin(1)
        for H in range(hmax, -1, -1):
            Sl = os_[sb[H]:sb[H + 1]]
            if not len(Sl):
                continue
            pp = self.slot_par[Sl]
            Sl, pp = Sl[picked[pp]], pp[picked[pp]]
            if not len(Sl):
                continue
            plo, phi = slo[pp, lay[pp]], shi[pp, lay[pp]]
            x1 = RMa[Sl, plo, phi].long()
            e = sarg[Sl, x1]
            k_ = bk[e, x1]
            y1 = fa1[e, k_, x1].long() if flt else x1
            x2 = a1[e, k_, y1].long()
            y2 = fa2[e, k_, x2].long() if flt else x2
            x3 = a2[e, k_, y2].long()
            ch = self.e_child[e]
            picked[ch] = True; par[ch] = pp; lay[ch] = x3; l1[ch] = x1; l2[ch] = x2; f1[ch] = y1; f2[ch] = y2
            ctyp[ch] = typ[e, k_]; cmid[ch] = mid[e, k_]
        ar_n = torch.arange(N, device=dev)
        out = {'picked': picked, 'parent': par, 'lay': lay, 'slo': slo[ar_n, lay], 'shi': shi[ar_n, lay],
               'l1': l1, 'l2': l2, 'typ': ctyp, 'mid': cmid, 'cost': cost[ar_n, lay], 'f1': f1, 'f2': f2}
        out['p1'], out['p2'] = _change_points(G, self.X, self.Y, out)
        return out

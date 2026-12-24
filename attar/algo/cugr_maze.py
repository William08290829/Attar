"""The maze stage of attar.algo.cugr (_maze_trees) on the GPU: the nets of a batch at once, each in its window, on the
same 2D view of the present costs (per gcell edge its cheapest layer's) with states (gcell, direction) and a bend
costing via_cost. A shortest path search as sweeps (the Bellman-Ford relaxation of a row or column in one prefix-min
scan each way; rows, then columns, until nothing changes: a sweep per bend of the paths) instead of Dijkstra's queue:
one program per window row or column (GPU maze routing by sweeps, as InstantGR / GAMER). Each net's tree grows from
its root pin: the nearest pin not on the tree joins it by its shortest path (traced back run by run), the distances
warm-started from the last step's. The same trees as the CPU maze up to ties between equal-cost paths."""
import numpy as np
import torch
import triton
import triton.language as tl

INF = tl.constexpr(float('inf'))
MAXRUN = 512                # runs (bends + 1) of one path at most (more: the net is left to its old tree)
# Blocks are at least a warp wide (32): on Triton 3.0 a 16-wide block (each element held by two threads of the one warp)
# let _grow's threads disagree on the trace-back's loop control, so the barriers of its reductions were reached by part
# of the warp only and the launch never returned (RTX 3080 Ti; a block of 32 or more is fine there and on newer Triton)
MINBLOCK = 32


@triton.jit
def _cmin(a, b):
    return tl.minimum(a, b)


@triton.jit(do_not_specialize=['nx'])
def _relax(DS, DO, C, QI, MAPN, MAPR, X0, Y0, WW, HH, OFF, ACT, FS, FO, OB, CHG, via, nx, HORIZ: tl.constexpr,
           BLOCK: tl.constexpr):
    """One row (HORIZ) or column of a window: DS (the distances arriving along it) relaxed from DO (the other
    direction's) + via and along the line, both ways. Only lines flagged in FS (a cell of theirs changed since their
    last sweep); the lines of the other direction through a changed cell get flagged in FO (from OB, per net). QI:
    the lines (of the nets with pins left) of the programs."""
    q = tl.load(QI + tl.program_id(0))
    j = tl.load(MAPN + q)
    if (tl.load(ACT + j) != 0) & (tl.load(FS + q) != 0):
        r = tl.load(MAPR + q)
        W = tl.load(WW + j)
        H = tl.load(HH + j)
        x0 = tl.load(X0 + j)
        y0 = tl.load(Y0 + j)
        off = tl.load(OFF + j)
        k = tl.arange(0, BLOCK)
        if HORIZ:
            n = W
            cell = off + r * W + k
            cq = (y0 + r) * (nx - 1) + x0 + k
        else:
            n = H
            cell = off + k * W + r
            cq = (y0 + k) * nx + x0 + r
        m = k < n
        d = tl.load(DS + cell, mask=m, other=INF)
        o = tl.load(DO + cell, mask=m, other=INF)
        seed = tl.minimum(d, o + via)
        c = tl.load(C + cq, mask=k < n - 1, other=0.0)
        P = tl.cumsum(c, 0) - c                                     # prefix cost to position k
        F = P + tl.associative_scan(seed - P, 0, _cmin)
        B = tl.associative_scan(seed + P, 0, _cmin, reverse=True) - P
        nd = tl.minimum(tl.minimum(F, B), seed)
        thr = tl.where(d < INF, d - 1e-9 * (1.0 + d), INF)
        ch = m & (nd < thr)
        tl.store(DS + cell, nd, mask=ch)
        if tl.sum(ch.to(tl.int32), 0) > 0:
            tl.store(CHG + j, 1)
            tl.store(FO + tl.load(OB + j) + k, tl.full([BLOCK], 1, tl.int8), mask=ch)
        tl.store(FS + q, 0)         # (last: before the reductions above a warp could clear it under a slower one)


@triton.jit
def _run_back(DO, SRC, C, off, x0, y0, W, H, nx, pos, line, via, HORIZ: tl.constexpr, BLOCK: tl.constexpr):
    """From position pos on a row (HORIZ) / column `line` of a window, where the run arriving there starts: argmin
    over the line of (0 on the tree, else the other direction's distance + via) + the cost between; and whether
    that start is on the tree."""
    k = tl.arange(0, BLOCK)
    if HORIZ:
        n = W
        cell = off + line * W + k
        cq = (y0 + line) * (nx - 1) + x0 + k
    else:
        n = H
        cell = off + k * W + line
        cq = (y0 + k) * nx + x0 + line
    m = k < n
    src = tl.load(SRC + cell, mask=m, other=0) != 0
    o = tl.load(DO + cell, mask=m, other=INF)
    seed = tl.where(m, tl.where(src, 0.0, o + via), INF)
    c = tl.load(C + cq, mask=k < n - 1, other=0.0)
    P = tl.cumsum(c, 0) - c
    Pp = tl.sum(tl.where(k == pos, P, 0.0), 0)
    v = tl.where(m, seed + tl.abs(Pp - P), INF)
    _, am = tl.min(v, 0, return_indices=True, return_indices_tie_break_left=True)
    hit = tl.sum(tl.where(k == am, src.to(tl.int32), 0), 0) != 0
    return am, hit


@triton.jit
def _mark(DH, DV, SRC, FR, FC, rb, cb, off, W, line, lo, hi, HORIZ: tl.constexpr, BLOCK: tl.constexpr):
    """A run's cells (positions lo..hi of a row (HORIZ) / column `line`) join the tree: distance 0; their rows and
    columns flagged for the next sweeps."""
    k = tl.arange(0, BLOCK)
    on = (k >= lo) & (k <= hi)
    one = tl.full([BLOCK], 1, tl.int8)
    if HORIZ:
        cell = off + line * W + k
        tl.store(FR + rb + line, 1)
        tl.store(FC + cb + k, one, mask=on)
    else:
        cell = off + k * W + line
        tl.store(FC + cb + line, 1)
        tl.store(FR + rb + k, one, mask=on)
    tl.store(SRC + cell, tl.full([BLOCK], 1, tl.int8), mask=on)
    tl.store(DH + cell, tl.zeros([BLOCK], tl.float64), mask=on)
    tl.store(DV + cell, tl.zeros([BLOCK], tl.float64), mask=on)


@triton.jit(do_not_specialize=['nx', 'segcap'])
def _grow(DH, DV, SRC, EH, EV, PINS, PPTR, PDONE, X0, Y0, WW, HH, OFF, ACT, FR, FC, RB, CB, FAIL, SEG, NSEG, RUN, via,
          nx, segcap,
          BW: tl.constexpr, BH: tl.constexpr, MAXRUN: tl.constexpr):
    """Per net: its nearest pin not on the tree joins it by the shortest path, traced back run by run (segments
    appended to SEG: net, x0, y0, x1, y1)."""
    j = tl.program_id(0)
    if tl.load(ACT + j) != 0:
        W = tl.load(WW + j)
        H = tl.load(HH + j)
        x0 = tl.load(X0 + j)
        y0 = tl.load(Y0 + j)
        off = tl.load(OFF + j)
        rb = tl.load(RB + j)
        cb = tl.load(CB + j)
        p0 = tl.load(PPTR + j)
        p1 = tl.load(PPTR + j + 1)
        best = tl.full([], INF, tl.float64)
        bp = p0 * 0 - 1
        for p in range(p0, p1):
            if tl.load(PDONE + p) == 0:
                c = tl.load(PINS + p)
                dd = tl.minimum(tl.load(DH + off + c), tl.load(DV + off + c))
                if dd < best:
                    best = dd
                    bp = p
        left = 0
        for p in range(p0, p1):
            left += (tl.load(PDONE + p) == 0).to(tl.int32)
        # (the flags this program reads, PDONE and ACT, written only at its end: a warp's store must not reach the
        # loads of a slower one, whose path through the barriers of the reductions would then differ)
        act = (left > 1).to(tl.int32)
        if bp < 0:
            if left > 0:
                tl.store(FAIL + j, 1)                               # a pin not reachable in the window
            act = 0
        else:
            c = tl.load(PINS + bp)
            x = c % W
            y = c // W
            s = (tl.load(DH + off + c) > tl.load(DV + off + c)).to(tl.int32)      # 0: arriving horizontally
            done = (tl.load(SRC + off + c) != 0).to(tl.int32)
            # trace back run by run (the runs kept in RUN: the tree is not touched until the path is whole)
            nr = 0
            while (done == 0) & (nr < MAXRUN):
                if s == 0:
                    am, hit = _run_back(DV, SRC, EH, off, x0, y0, W, H, nx, x, y, via, True, BW)
                    line = y
                    a = x
                    x = am.to(tl.int64)
                    b = x
                else:
                    am, hit = _run_back(DH, SRC, EV, off, x0, y0, W, H, nx, y, x, via, False, BH)
                    line = x
                    a = y
                    y = am.to(tl.int64)
                    b = y
                r = RUN + (j * MAXRUN + nr) * 4
                tl.store(r, s.to(tl.int64))
                tl.store(r + 1, line)
                tl.store(r + 2, tl.minimum(a, b))
                tl.store(r + 3, tl.maximum(a, b))
                nr += 1
                done = hit.to(tl.int32)
                s = 1 - s
            tl.debug_barrier()          # (RUN's last rows, stored by one thread, seen by every warp before reading it)
            if done == 0:
                tl.store(FAIL + j, 1)
                act = 0
            else:
                for q_ in range(nr):
                    r = RUN + (j * MAXRUN + q_) * 4
                    hz = tl.load(r)
                    line = tl.load(r + 1)
                    lo = tl.load(r + 2)
                    hi = tl.load(r + 3)
                    if hz == 0:
                        _mark(DH, DV, SRC, FR, FC, rb, cb, off, W, line, lo, hi, True, BW)
                    else:
                        _mark(DH, DV, SRC, FR, FC, rb, cb, off, W, line, lo, hi, False, BH)
                    if lo < hi:
                        q = tl.atomic_add(NSEG, 1)
                        if q < segcap:
                            tl.store(SEG + q * 5, j.to(tl.int64))
                            if hz == 0:
                                tl.store(SEG + q * 5 + 1, x0 + lo)
                                tl.store(SEG + q * 5 + 2, y0 + line)
                                tl.store(SEG + q * 5 + 3, x0 + hi)
                                tl.store(SEG + q * 5 + 4, y0 + line)
                            else:
                                tl.store(SEG + q * 5 + 1, x0 + line)
                                tl.store(SEG + q * 5 + 2, y0 + lo)
                                tl.store(SEG + q * 5 + 3, x0 + line)
                                tl.store(SEG + q * 5 + 4, y0 + hi)
        if bp >= 0:
            tl.store(PDONE + bp, 1)
        tl.store(ACT + j, act)


def _search(jobs, eh, ev, nx, via_cost, dev, sweeps=3):
    """The trees' segments of jobs (net, x0, y0, W, H, pin cells (local, the root first)): (SEG rows, failed nets)."""
    nb = len(jobs)
    i64 = lambda a: torch.as_tensor(np.asarray(a, np.int64), device=dev)  # noqa: E731
    Ws = np.array([j[3] for j in jobs], np.int64); Hs = np.array([j[4] for j in jobs], np.int64)
    off = np.r_[0, np.cumsum(Ws * Hs)]
    tot = int(off[-1])
    DH = torch.full((tot,), float('inf'), dtype=torch.float64, device=dev)
    DV = torch.full((tot,), float('inf'), dtype=torch.float64, device=dev)
    SRC = torch.zeros(tot, dtype=torch.int8, device=dev)
    pins = [j[5] for j in jobs]
    pptr = np.r_[0, np.cumsum([len(p) for p in pins])]
    roots = off[:-1] + np.array([p[0] for p in pins], np.int64)
    rt = i64(roots)
    DH[rt] = 0.0; DV[rt] = 0.0; SRC[rt] = 1
    PINS = i64(np.concatenate(pins)); PPTR = i64(pptr)
    pdone = np.zeros(len(PINS), np.int8); pdone[pptr[:-1]] = 1
    PDONE = torch.as_tensor(pdone, device=dev)
    X0 = i64([j[1] for j in jobs]); Y0 = i64([j[2] for j in jobs]); WW = i64(Ws); HH = i64(Hs); OFF = i64(off)
    ACT = torch.as_tensor((np.diff(pptr) > 1).astype(np.int32), device=dev)
    FAIL = torch.zeros(nb, dtype=torch.int32, device=dev)
    CHG = torch.zeros(nb, dtype=torch.int32, device=dev)
    RN = i64(np.repeat(np.arange(nb), Hs)); RR = i64(np.concatenate([np.arange(h) for h in Hs]))
    CN = i64(np.repeat(np.arange(nb), Ws)); CR = i64(np.concatenate([np.arange(w) for w in Ws]))
    BW = max(MINBLOCK, triton.next_power_of_2(int(Ws.max())))
    BH = max(MINBLOCK, triton.next_power_of_2(int(Hs.max())))
    segcap = int(64 * len(PINS) + 1024)
    SEG = torch.zeros((segcap, 5), dtype=torch.int64, device=dev)
    NSEG = torch.zeros(1, dtype=torch.int32, device=dev)
    RUN = torch.zeros((nb, MAXRUN, 4), dtype=torch.int64, device=dev)          # (per net, its path's runs)
    nw = lambda b: max(1, min(8, b // 128))  # noqa: E731
    rb = np.r_[0, np.cumsum(Hs)[:-1]]; cb = np.r_[0, np.cumsum(Ws)[:-1]]
    RB, CB = i64(rb), i64(cb)
    FR = torch.zeros(len(RN), dtype=torch.int8, device=dev); FC = torch.zeros(len(CN), dtype=torch.int8, device=dev)
    r0 = np.array([p[0] for p in pins], np.int64)
    FR[i64(rb + r0 // Ws)] = 1; FC[i64(cb + r0 % Ws)] = 1             # (the roots' row and column)
    npin = np.diff(pptr)
    rn, cn = np.repeat(np.arange(nb), Hs), np.repeat(np.arange(nb), Ws)
    p2 = lambda v: np.maximum(MINBLOCK, 1 << np.ceil(np.log2(np.maximum(v, 1))).astype(np.int64))  # noqa: E731
    bw, bh = p2(Ws)[rn], p2(Hs)[cn]                         # (per line its block: the length of its net's lines)

    def groups(sel, blk):
        """The lines sel by block size: [(lines, block)], one launch each (lines of a direction are independent)."""
        return [(i64(sel[blk[sel] == b]), int(b)) for b in np.unique(blk[sel])]
    maxpass = 2 * int((Ws * Hs).max()) + 2                 # (Bellman-Ford: a pass settles at least one more state)
    na = -1
    for step in range(int(npin.max()) - 1):                # a pin per net per step (no host check of who is left)
        if (npin > step + 1).sum() != na:                   # the lines of the nets with pins left (the others' are
            na = (npin > step + 1).sum()                    # all inactive)
            GR = groups(np.nonzero(npin[rn] > step + 1)[0], bw); GC = groups(np.nonzero(npin[cn] > step + 1)[0], bh)
        for _ in range(maxpass):                            # sweeps until a pass of them changes nothing
            for _ in range(sweeps):
                CHG.zero_()
                for QR, B in GR:
                    _relax[(len(QR),)](DH, DV, eh, QR, RN, RR, X0, Y0, WW, HH, OFF, ACT, FR, FC, CB, CHG, via_cost,
                                       nx, HORIZ=True, BLOCK=B, num_warps=nw(B))
                for QC, B in GC:
                    _relax[(len(QC),)](DV, DH, ev, QC, CN, CR, X0, Y0, WW, HH, OFF, ACT, FC, FR, RB, CHG, via_cost,
                                       nx, HORIZ=False, BLOCK=B, num_warps=nw(B))
            if not bool(CHG.any()):
                break
        else:
            raise RuntimeError('cugr maze: the sweeps did not settle in %d passes (a GPU or Triton problem)' % maxpass)
        _grow[(nb,)](DH, DV, SRC, eh, ev, PINS, PPTR, PDONE, X0, Y0, WW, HH, OFF, ACT, FR, FC, RB, CB, FAIL, SEG, NSEG,
                     RUN, via_cost, nx, segcap, BW=BW, BH=BH, MAXRUN=MAXRUN, num_warps=nw(max(BW, BH)))
    ns = int(NSEG.item())
    if ns > segcap:
        raise RuntimeError('cugr maze: %d segments, more than %d' % (ns, segcap))
    from .cugr import _d2h
    return _d2h(SEG[:ns]), np.nonzero(FAIL.cpu().numpy())[0]


def _tree(segs, px, py, pfl, pfh, L):
    """A net's tree from its segments (x0, y0, x1, y1; disjoint but at their ends) and pins (root first): nodes at
    pins, segment ends and where a segment ends on another one; (x, y, fl, fh, parent, depth)."""
    pk = {}
    for x, y, f0, f1 in zip(px.tolist(), py.tolist(), pfl.tolist(), pfh.tolist()):
        o0, o1 = pk.get((x, y), (L - 1, 0))
        pk[(x, y)] = (min(o0, f0), max(o1, f1))
    pts = dict.fromkeys([(int(px[0]), int(py[0]))])
    for s in segs.tolist():
        pts[(s[0], s[1])] = None; pts[(s[2], s[3])] = None
    for k in pk:
        pts[k] = None
    P = np.array(list(pts), np.int64).reshape(-1, 2)
    idx = {k: i for i, k in enumerate(pts)}
    adj = [[] for _ in range(len(P))]
    for xa, ya, xb, yb in segs.tolist():
        if ya == yb:
            on = np.nonzero((P[:, 1] == ya) & (P[:, 0] >= min(xa, xb)) & (P[:, 0] <= max(xa, xb)))[0]
            on = on[np.argsort(P[on, 0])]
        else:
            on = np.nonzero((P[:, 0] == xa) & (P[:, 1] >= min(ya, yb)) & (P[:, 1] <= max(ya, yb)))[0]
            on = on[np.argsort(P[on, 1])]
        for u, v in zip(on[:-1].tolist(), on[1:].tolist()):
            adj[u].append(v); adj[v].append(u)
    n = len(P)
    par = np.full(n, -2, np.int64); dep = np.zeros(n, np.int64)
    r = idx[(int(px[0]), int(py[0]))]
    par[r] = -1
    order = [r]
    for u in order:
        for v in adj[u]:
            if par[v] == -2:
                par[v] = u; dep[v] = dep[u] + 1; order.append(v)
    if len(order) != n:
        return None                                            # (not one tree: left to the old one)
    o = np.asarray(order, np.int64)
    new = np.empty(n, np.int64); new[o] = np.arange(n)
    P = P[o]; par = np.where(par[o] >= 0, new[np.maximum(par[o], 0)], -1); dep = dep[o]
    info = [pk.get((int(x), int(y)), (L - 1, 0)) for x, y in P.tolist()]
    return (P[:, 0], P[:, 1], np.array([i[0] for i in info], np.int64), np.array([i[1] for i in info], np.int64),
            par, dep)


def maze_trees(G, T, nets, margin, via_cost, L, max_pins=256, max_states=1 << 20, max_cells=1 << 25):
    """cugr._maze_trees on the GPU (the same arguments and result); the nets in chunks of max_cells window cells."""
    dev = G.dev
    eh = torch.where(G.okh[:, None, None], G.eh, float('inf')).min(0).values.contiguous()     # [ny][nx - 1]
    ev = torch.where(G.okv[:, None, None], G.ev, float('inf')).min(0).values.contiguous()     # [ny - 1][nx]
    nx, ny = G.nx, G.ny
    lut = np.zeros(int(max(T['net'].max(initial=0), max(nets, default=0))) + 2, bool)
    lut[np.asarray(nets, np.int64)] = True                  # (a dead node's net, -1, reads the last entry: False)
    sel = np.nonzero(lut[T['net']])[0]
    order = sel[np.argsort(T['net'][sel], kind='stable')]   # the nets' nodes by net (not every node: T is large)
    tn = T['net'][order]
    jobs, info = [], []
    for n in nets:
        a, b = np.searchsorted(tn, [n, n + 1])
        idx = order[a:b]
        pins = idx[T['fl'][idx] <= T['fh'][idx]]
        roots = idx[T['parent'][idx] < 0]
        if not len(roots) or len(pins) > max_pins:
            continue
        pins = np.r_[roots[0], pins[pins != roots[0]]]
        px, py = T['x'][pins], T['y'][pins]
        x0, x1 = max(0, int(px.min()) - margin), min(nx - 1, int(px.max()) + margin)
        y0, y1 = max(0, int(py.min()) - margin), min(ny - 1, int(py.max()) + margin)
        W, H = x1 - x0 + 1, y1 - y0 + 1
        if 2 * W * H > max_states:
            continue
        cells = (py - y0) * W + (px - x0)
        _, first = np.unique(cells, return_index=True)
        uc = cells[np.sort(first)]                                 # distinct cells, the root's first
        jobs.append((int(n), x0, y0, W, H, uc))
        info.append((px, py, T['fl'][pins], T['fh'][pins]))
    out = {k: [] for k in ('net', 'x', 'y', 'fl', 'fh', 'parent', 'depth')}
    done = []
    base = 0
    o = np.argsort([max(j[3], j[4]) for j in jobs], kind='stable')       # chunks of similar window sizes
    k = 0
    while k < len(o):
        cells, e = 0, k
        while e < len(o) and (e == k or cells + jobs[o[e]][3] * jobs[o[e]][4] <= max_cells):
            cells += jobs[o[e]][3] * jobs[o[e]][4]; e += 1
        ch = [jobs[i] for i in o[k:e]]
        seg, fail = _search(ch, eh, ev, nx, via_cost, dev)
        fail = set(fail.tolist())
        # (rows appended by atomics, in no fixed order: sorted whole, so the trees' node order is reproducible)
        so = np.lexsort(seg[:, ::-1].T) if len(seg) else np.zeros(0, np.int64)
        seg = seg[so]
        sp = np.searchsorted(seg[:, 0], np.arange(len(ch) + 1)) if len(seg) else np.zeros(len(ch) + 1, np.int64)
        for c, i in enumerate(o[k:e]):
            if c in fail:
                continue
            px, py, pfl, pfh = info[i]
            r = _tree(seg[sp[c]:sp[c + 1], 1:], px, py, pfl, pfh, L)
            if r is None:
                continue
            x, y, fl, fh, par, dep = r
            m = len(x)
            out['net'].append(np.full(m, jobs[i][0], np.int64)); out['x'].append(x); out['y'].append(y)
            out['fl'].append(fl); out['fh'].append(fh)
            out['parent'].append(np.where(par >= 0, par + base, -1)); out['depth'].append(dep)
            base += m
            done.append(jobs[i][0])
        k = e
    res = {k: (np.concatenate(v) if v else np.zeros(0, np.int64)) for k, v in out.items()}
    res['nets'] = np.asarray(done, np.int64)
    return res

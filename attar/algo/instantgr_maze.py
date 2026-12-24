"""The third stage of attar.algo.instantgr: CUGR 2.0's maze routing on a sparsified grid (MazeRoute, SparseGrid,
GridGraph::extractWireCostView), batched over nets.

CUGR 2.0: per net (all the nets over an overflowing edge ripped up first; the nets by half perimeter, smallest first)
a 2D graph over the whole die with the columns of every interval-th x (from an offset that steps by one per net) and
of the net's pins, the rows likewise; two vertices per (column, row): one per direction, joined by a via (its unit
cost; free at a pin); an edge between neighbors of a row (column) costing the wire cost view summed between them: per
gcell edge, per direction, its length x (unit wire cost + the least unit short cost of its layers x logistic(the
capacity of its layers - their demand, slope 0.5)) (one when the capacity is below a track). Dijkstra from the first
pin, each pin found joining the tree; the tree's nodes: pins, ends and junctions (collinear ones merged); then the
layer DP over it (no detours); the wire cost view updated along the net's route.

Here the nets of a batch at once: their sparse graphs stacked as windows of one cost image, routed by cugr_maze's
GPU sweeps (bends costing via_cost everywhere, pins too); the wire cost view taken per batch (each batch against
the routes of the ones before it, as CUGR 2.0's per net updates).
"""
import numpy as np
import torch

import triton

from .cugr_maze import MAXRUN, MINBLOCK, _grow, _relax, _tree


def wire_cost_view(G, slope=0.5):
    """CUGR 2.0's wire cost view in cugr's units (a gcell of wire: G.wl): horizontal [ny][nx - 1], vertical
    [ny - 1][nx], per gcell edge wl + the least short cost of the direction's layers x logistic(capacity - demand of
    those layers summed, slope) (1 when the capacity is below one track)."""
    out = []
    for ok, c, dm in ((G.okh, G.ch, G.dh), (G.okv, G.cv, G.dv)):
        cap = (c * ok[:, None, None]).sum(0).double()
        dem = (dm * ok[:, None, None]).sum(0).double()
        sh = float(G.short[ok].min()) if bool(ok.any()) else 0.0
        lg = torch.where(cap < 1, torch.ones_like(cap), torch.sigmoid(-slope * (cap - dem)))
        out.append(G.wl + sh * lg)
    return out


def _search(jobs, eh, ev, nx, via_cost, dev, sweeps=3, check=1, graphs=True):
    """cugr_maze._search (the same kernels, distances and trees), its sweeps launched as a CUDA graph (graphs): a round
    of them over all the lines of the batch (those of the nets done skip themselves) captured once per batch, replayed
    `check` rounds between two looks at whether the last sweep changed anything (one after convergence changes
    nothing)."""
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

    def sweep_round():
        for _ in range(sweeps):
            CHG.zero_()
            for QR, B in GR:
                _relax[(len(QR),)](DH, DV, eh, QR, RN, RR, X0, Y0, WW, HH, OFF, ACT, FR, FC, CB, CHG, via_cost,
                                   nx, HORIZ=True, BLOCK=B, num_warps=nw(B))
            for QC, B in GC:
                _relax[(len(QC),)](DV, DH, ev, QC, CN, CR, X0, Y0, WW, HH, OFF, ACT, FC, FR, RB, CHG, via_cost,
                                   nx, HORIZ=False, BLOCK=B, num_warps=nw(B))
    if graphs:                                              # all the lines in every round (the done nets' lines
        GR = groups(np.arange(len(rn)), bw)                 # skip themselves: ACT), one graph for the batch
        GC = groups(np.arange(len(cn)), bh)
    maxpass = 2 * int((Ws * Hs).max()) + 2                 # (Bellman-Ford: a pass settles at least one more state)
    na = -1
    graph = None
    for step in range(int(npin.max()) - 1):                # a pin per net per step (no host check of who is left)
        if not graphs and (npin > step + 1).sum() != na:    # the lines of the nets with pins left (the others' are
            na = (npin > step + 1).sum()                    # all inactive)
            GR = groups(np.nonzero(npin[rn] > step + 1)[0], bw); GC = groups(np.nonzero(npin[cn] > step + 1)[0], bh)
        first = True
        passes = 0
        while True:                                         # sweeps until one changes nothing
            if passes > maxpass:
                raise RuntimeError('instantgr maze: the sweeps did not settle in %d passes (a GPU or Triton problem)'
                                   % maxpass)
            if graphs and graph is None and not first:      # (captured after a round that compiled the kernels)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    sweep_round()
            passes += 1 if first else check
            for r in range(1 if first else check):
                if graph is not None:
                    graph.replay()
                else:
                    sweep_round()
            first = False
            if not bool(CHG.any()):
                break
        _grow[(nb,)](DH, DV, SRC, eh, ev, PINS, PPTR, PDONE, X0, Y0, WW, HH, OFF, ACT, FR, FC, RB, CB, FAIL, SEG, NSEG,
                     RUN, via_cost, nx, segcap, BW=BW, BH=BH, MAXRUN=MAXRUN, num_warps=nw(max(BW, BH)))
    ns = int(NSEG.item())
    if ns > segcap:
        raise RuntimeError('instantgr maze: %d segments, more than %d' % (ns, segcap))
    from .cugr import _d2h
    return _d2h(SEG[:ns]), np.nonzero(FAIL.cpu().numpy())[0]


def _lines(size, interval, offset, pins):
    """The sparse lines of a die side: every interval-th from offset, and the pins' (sorted, distinct)."""
    return np.union1d(np.arange(offset % interval, size, interval), pins)


def sparse_maze_trees(G, eh, ev, jobs, via_cost, L, interval=10, max_cells=1 << 25):
    """New trees for jobs: (net, offset, pins' x, y, fl, fh (the root first)), each on its sparse graph (see the
    module docstring) over the wire cost view (eh [ny][nx - 1], ev [ny - 1][nx]). Returns as cugr's maze (net, x, y,
    fl, fh, parent (local), depth, nets: the nets done)."""
    dev, nx, ny = G.dev, G.nx, G.ny
    PH = torch.cat([torch.zeros(ny, 1, dtype=torch.float64, device=dev), eh.cumsum(1)], 1)          # [ny][nx]
    PV = torch.cat([torch.zeros(nx, 1, dtype=torch.float64, device=dev), ev.T.cumsum(1)], 1)        # [nx][ny]
    grids = []
    for n, off, px, py, pfl, pfh in jobs:
        xs = _lines(nx, interval, off, px); ys = _lines(ny, interval, off, py)
        grids.append((xs, ys))
    out = {k: [] for k in ('net', 'x', 'y', 'fl', 'fh', 'parent', 'depth')}
    done = []
    base = 0
    sizes = np.array([len(xs) * len(ys) for xs, ys in grids], np.int64)
    k = 0
    while k < len(jobs):
        e, cells = k, 0
        while e < len(jobs) and (e == k or cells + sizes[e] <= max_cells):
            cells += sizes[e]; e += 1
        ch = range(k, e)
        Ws = np.array([len(grids[i][0]) for i in ch], np.int64); Hs = np.array([len(grids[i][1]) for i in ch], np.int64)
        Wm = int(Ws.max())
        roff = np.r_[0, np.cumsum(Hs)]
        R = int(roff[-1])
        # the cost image: per net its sparse graph's edges in rows roff..: horizontal [R][Wm - 1], vertical [R - 1][Wm]
        EH = torch.full((R, max(Wm - 1, 1)), float('inf'), dtype=torch.float64, device=dev)
        EV = torch.full((max(R - 1, 1), Wm), float('inf'), dtype=torch.float64, device=dev)
        xs_all = torch.as_tensor(np.concatenate([grids[i][0] for i in ch]), device=dev)
        ys_all = torch.as_tensor(np.concatenate([grids[i][1] for i in ch]), device=dev)
        xo = np.r_[0, np.cumsum(Ws)]; yo = roff
        for j, i in enumerate(ch):
            xs = xs_all[xo[j]:xo[j + 1]]; ys = ys_all[yo[j]:yo[j + 1]]
            W, H = int(Ws[j]), int(Hs[j])
            if W > 1:
                EH[roff[j]:roff[j] + H, :W - 1] = PH[ys][:, xs[1:]] - PH[ys][:, xs[:-1]]
            if H > 1:
                EV[roff[j]:roff[j] + H - 1, :W] = (PV[xs][:, ys[1:]] - PV[xs][:, ys[:-1]]).T
        js = []
        for j, i in enumerate(ch):
            n, off, px, py, pfl, pfh = jobs[i]
            xs, ys = grids[i]
            cells = np.searchsorted(ys, py) * len(xs) + np.searchsorted(xs, px)
            _, first = np.unique(cells, return_index=True)
            js.append((int(n), 0, int(roff[j]), int(Ws[j]), int(Hs[j]), cells[np.sort(first)]))
        seg, fail = _search(js, EH.contiguous(), EV.contiguous(), Wm, via_cost, dev)
        fail = set(fail.tolist())
        so = np.lexsort(seg[:, ::-1].T) if len(seg) else np.zeros(0, np.int64)
        seg = seg[so]
        sp = np.searchsorted(seg[:, 0], np.arange(len(js) + 1)) if len(seg) else np.zeros(len(js) + 1, np.int64)
        for j, i in enumerate(ch):
            if j in fail:
                continue
            n, off, px, py, pfl, pfh = jobs[i]
            xs, ys = grids[i]
            s = seg[sp[j]:sp[j + 1], 1:].copy()
            s[:, [1, 3]] -= roff[j]
            s = np.stack([xs[s[:, 0]], ys[s[:, 1]], xs[s[:, 2]], ys[s[:, 3]]], 1) if len(s) else s
            r = _tree(s, px, py, pfl, pfh, L)
            if r is None:
                continue
            x, y, fl, fh, par, dep = r
            m = len(x)
            out['net'].append(np.full(m, n, np.int64)); out['x'].append(x); out['y'].append(y)
            out['fl'].append(fl); out['fh'].append(fh)
            out['parent'].append(np.where(par >= 0, par + base, -1)); out['depth'].append(dep)
            base += m
            done.append(n)
        k = e
    res = {k: (np.concatenate(v) if v else np.zeros(0, np.int64)) for k, v in out.items()}
    res['nets'] = np.asarray(done, np.int64)
    return res

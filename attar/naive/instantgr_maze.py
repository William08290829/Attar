"""The third stage of attar.naive.instantgr: CUGR 2.0's maze routing on a sparsified grid (MazeRoute, SparseGrid,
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

from .cugr_maze import _search, _tree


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

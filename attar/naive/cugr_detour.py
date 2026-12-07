"""Trunk detours for attar.naive.cugr (CUGR 2.0's second stage, PatternRoute::constructDetours), batched over nets.

CUGR 2.0 adds to a net's routing DAG, for every chain of collinear congested segments (a trunk, with the segments
that leave it: its stems), copies of the trunk shifted sideways (its Steiner points moving with it, pins staying
where they are with a new stem to them), about target_detour_count shifts within the range where the stems grow by at
most max_detour_ratio x the trunk's length, and lets the layer DP choose. Here, for all the nets of a batch at once:

1. Each net's present route (its legs) as a 2D graph of unit gcell edges; its nodes: pins, branch points, ends and
   bends; its edges: the straight runs between them.
2. Trunks: per direction, the connected runs of edges on one row (horizontal) or column (vertical) with an edge over
   the congestion view (a gcell edge with a layer of that direction used beyond capacity, as CUGR 2.0's). Stems: the
   perpendicular edges at a trunk's nodes (to their far node) and the trunk's pins (to themselves).
3. Shifts: per trunk the interval of positions where the stems' length grows by at most ratio x the trunk's length
   (the stems' length is convex in the position: a binary search per side), `count` positions spread over it; each
   priced on the present costs (net ripped up) as the trunk's wire plus its stems' wires, each on its cheapest layer,
   plus a via per stem of non-zero length. Not CUGR 2.0's exact choice by its DP over all shifts: the best shift by
   this estimate, then the net's new tree goes through the layer DP.
4. A trunk shifted when its best shift costs less than where it is; of a horizontal and a vertical trunk sharing a
   node, the one with the larger gain. Each node of a shifted trunk moves with it (a pin node stays, with a stem to
   its shifted copy); the net's new tree: its edges with the moved nodes, rooted as cugr's trees (_trees).
"""
import numpy as np
import torch

from .._d2h import numpy as _d2h

INF = float('inf')


def _runs(lo, hi):
    """Per run [lo, hi) its unit offsets: (run index, position) of every unit edge."""
    n = hi - lo
    rep = torch.repeat_interleave(torch.arange(len(lo), device=lo.device), n)
    start = torch.cumsum(n, 0) - n
    return rep, lo[rep] + torch.arange(int(n.sum()), device=lo.device) - start[rep]


def _member(sorted_keys, q):
    """Whether each of q is in sorted_keys (1D, ascending)."""
    if not len(sorted_keys):
        return torch.zeros_like(q, dtype=torch.bool)
    j = torch.searchsorted(sorted_keys, q).clamp(max=len(sorted_keys) - 1)
    return sorted_keys[j] == q


def congestion_view(G):
    """Per gcell edge, whether a layer of its direction is used beyond capacity: horizontal [ny][nx - 1], vertical
    [ny - 1][nx] (CUGR 2.0's congestion view)."""
    return (G.dh > G.ch).any(0), (G.dv > G.cv).any(0)


def detour_trees(G, T, sol, nodes, cong, pins, ratio=0.25, count=20, chunk=1 << 22):
    """New trees for the nets of `nodes` (their alive tree nodes, global, numpy) whose congested trunks have a cheaper
    shift (see the module docstring). cong: congestion_view(G) (taken before the nets were ripped up); G's costs: the
    present ones with the nets ripped up. pins: (gp, play, p_net, ok, drv, E, L, trees) with trees cugr's _trees.
    Returns the new trees as cugr's maze (net, x, y, fl, fh, parent (local), depth, nets) and stats (trunks, shifted)."""
    from .cugr import _legs
    dev, nx, ny = G.dev, G.nx, G.ny
    empty = {k: np.zeros(0, np.int64) for k in ('net', 'x', 'y', 'fl', 'fh', 'parent', 'depth', 'nets')}
    if not len(nodes):
        return empty, (0, 0)
    idx = torch.as_tensor(nodes, device=dev)
    legs, _, _ = _legs(T, sol, idx, dev)
    # 1. unit edges (net, lower gcell, direction), distinct; key ((net ny + y) nx + x) 2 + (0 horizontal, 1 vertical)
    keys = []
    for hz, line, a, b, _, ii in legs:
        m = a != b
        hz, line, a, b, ii = hz[m], line[m], a[m], b[m], ii[m]
        rep, p = _runs(torch.minimum(a, b), torch.maximum(a, b))
        h = hz[rep]; ln = line[rep]; net = T['net_t'][ii][rep]
        x = torch.where(h, p, ln); y = torch.where(h, ln, p)
        keys.append(((net * ny + y) * nx + x) * 2 + (~h).long())
    ek = torch.unique(torch.cat(keys)) if keys else torch.zeros(0, dtype=torch.long, device=dev)
    if not len(ek):
        return empty, (0, 0)
    eh = (ek & 1) == 0
    g0 = ek >> 1
    g1 = torch.where(eh, g0 + 1, g0 + nx)
    # gcells, their degrees per direction; pins: the tree nodes with a pin layer range
    ends = torch.cat([g0, g1])
    U, inv = torch.unique(ends, return_inverse=True)
    hh = torch.cat([eh, eh])
    degh = torch.bincount(inv[hh], minlength=len(U)); degv = torch.bincount(inv[~hh], minlength=len(U))
    pn = idx[torch.as_tensor(T['fl'][nodes] <= T['fh'][nodes], device=dev)]
    pk = torch.unique((T['net_t'][pn] * ny + T['y_t'][pn]) * nx + T['x_t'][pn])
    ispin = _member(pk, U)
    isnode = ispin | (degh + degv != 2) | ((degh == 1) & (degv == 1))
    Nk = U[isnode]                                          # node gcells, by (net, y, x)
    nnet = Nk // (nx * ny); nx_ = Nk % nx; ny_ = (Nk // nx) % ny
    npin = ispin[isnode]
    nN = len(Nk)
    ekh = ek[eh]; ekv = ek[~eh]                             # (ascending)
    # 2. straight edges between consecutive nodes of a row (horizontal) / column (vertical) joined by unit edges
    i = torch.arange(nN - 1, device=dev)
    sh = (Nk[1:] // nx == Nk[:-1] // nx) & _member(ekh, Nk[:-1] * 2)
    hu, hv = i[sh], i[sh] + 1                               # horizontal edges (node ids), by (net, y, x)
    ov = torch.argsort((nnet * nx + nx_) * ny + ny_)        # nodes by (net, x, y)
    Ko = Nk[ov]
    cnet, cx = nnet[ov], nx_[ov]
    sv = (cnet[1:] == cnet[:-1]) & (cx[1:] == cx[:-1]) & _member(ekv, Ko[:-1] * 2 + 1)
    vu, vv = ov[:-1][sv], ov[1:][sv]                        # vertical edges, by (net, x, y)
    ch, cv = cong
    CPH = torch.cat([torch.zeros(ny, 1, device=dev), ch.float().cumsum(1)], 1)            # [ny][nx]
    CPV = torch.cat([torch.zeros(nx, 1, device=dev), cv.T.float().cumsum(1)], 1)          # [nx][ny]
    hcon = CPH[ny_[hu], nx_[hv]] > CPH[ny_[hu], nx_[hu]]
    vcon = CPV[nx_[vu], ny_[vv]] > CPV[nx_[vu], ny_[vu]]
    # 3. trunks: runs of edges joined end to start (one row / column of one net), with a congested edge
    trunk_of = []                   # per direction: per node its trunk (-1: none)
    tr = []                         # per direction: (net, position, a, b) of its congested trunks
    for u, v, con, pos, along in ((hu, hv, hcon, ny_, nx_), (vu, vv, vcon, nx_, ny_)):
        if not len(u):
            trunk_of.append(torch.full((nN,), -1, dtype=torch.long, device=dev))
            tr.append(tuple(torch.zeros(0, dtype=torch.long, device=dev) for _ in range(4)))
            continue
        brk = torch.ones(len(u), dtype=torch.bool, device=dev)
        brk[1:] = u[1:] != v[:-1]
        tid = torch.cumsum(brk.long(), 0) - 1
        nt = int(tid[-1]) + 1
        tcon = torch.zeros(nt, dtype=torch.long, device=dev).index_add_(0, tid, con.long()) > 0
        keep = torch.cumsum(tcon.long(), 0) - 1                 # congested trunks renumbered
        t_ = torch.where(tcon[tid], keep[tid], -1)
        to = torch.full((nN,), -1, dtype=torch.long, device=dev)
        to[u] = torch.maximum(to[u], t_); to[v] = torch.maximum(to[v], t_)
        trunk_of.append(to)
        m = t_ >= 0
        k = int(tcon.sum())
        a = torch.full((k,), 1 << 40, dtype=torch.long, device=dev).scatter_reduce(0, t_[m], along[u[m]], 'amin')
        b = torch.zeros(k, dtype=torch.long, device=dev).scatter_reduce(0, t_[m], along[v[m]], 'amax')
        tn = torch.zeros(k, dtype=torch.long, device=dev).scatter_reduce(0, t_[m], nnet[u[m]], 'amax')
        tp = torch.zeros(k, dtype=torch.long, device=dev).scatter_reduce(0, t_[m], pos[u[m]], 'amax')
        tr.append((tn, tp, a, b))
    nH = len(tr[0][0])
    nT = nH + len(tr[1][0])
    if not nT:
        return empty, (0, 0)
    tdir = torch.cat([torch.zeros(nH, dtype=torch.bool, device=dev), torch.ones(nT - nH, dtype=torch.bool, device=dev)])
    tnet = torch.cat([tr[0][0], tr[1][0]]); tpos = torch.cat([tr[0][1], tr[1][1]])
    ta = torch.cat([tr[0][2], tr[1][2]]); tb = torch.cat([tr[0][3], tr[1][3]])
    gt = [trunk_of[0], torch.where(trunk_of[1] >= 0, trunk_of[1] + nH, -1)]   # per node its trunk, global ids
    # stems: (trunk, line, far): perpendicular edges at a trunk's node, and the trunk's pins
    st_t, st_l, st_f = [], [], []
    for d, (u, v), line, far in ((0, (vu, vv), nx_, ny_), (1, (hu, hv), ny_, nx_)):
        for p, q in ((u, v), (v, u)):
            t = gt[d][p]
            m = t >= 0
            st_t.append(t[m]); st_l.append(line[p[m]]); st_f.append(far[q[m]])
        m = (gt[d] >= 0) & npin
        st_t.append(gt[d][m]); st_l.append(line[m]); st_f.append(far[m])
    st_t, st_l, st_f = torch.cat(st_t), torch.cat(st_l), torch.cat(st_f)
    # the shift interval: stems' length within ratio x the trunk's length of where it is (binary search per side)
    size = torch.where(tdir, nx, ny)                            # positions: rows (horizontal), columns (vertical)

    def stem_len(p):
        return torch.zeros(nT, dtype=torch.long, device=dev).index_add_(0, st_t, (st_f - p[st_t]).abs())
    base = stem_len(tpos)
    lim = base + (ratio * (tb - ta).double()).floor().long()
    lo_ok, lo_bad = tpos.clone(), torch.full_like(tpos, -1)     # lowest feasible: in (lo_bad, lo_ok]
    hi_ok, hi_bad = tpos.clone(), size.clone()
    for _ in range(int(max(nx, ny)).bit_length() + 1):
        mid = (lo_ok + lo_bad + 1) // 2
        f = stem_len(mid) <= lim
        go = lo_ok - lo_bad > 1
        lo_ok = torch.where(go & f, mid, lo_ok); lo_bad = torch.where(go & ~f, mid, lo_bad)
        mid = (hi_ok + hi_bad) // 2
        f = stem_len(mid) <= lim
        go = hi_bad - hi_ok > 1
        hi_ok = torch.where(go & f, mid, hi_ok); hi_bad = torch.where(go & ~f, mid, hi_bad)
    # candidate positions: slot 0 where the trunk is, then `count` + 1 spread over [lo_ok, hi_ok]
    D = count + 2
    k = torch.arange(count + 1, device=dev, dtype=torch.float64)
    spread = lo_ok[:, None] + torch.round(k[None] * (hi_ok - lo_ok)[:, None].double() / count).long()
    P = torch.cat([tpos[:, None], spread], 1)                  # (nT, D)
    cost = torch.zeros(nT, D, dtype=torch.float64, device=dev)
    per = max(1, chunk // (D * G.L))
    for s in range(0, nT, per):                                 # the trunks' wires
        e = min(nT, s + per)
        c = G.leg((~tdir[s:e])[:, None].expand(-1, D).reshape(-1), P[s:e].reshape(-1),
                  ta[s:e, None].expand(-1, D).reshape(-1), tb[s:e, None].expand(-1, D).reshape(-1)).min(1).values
        cost[s:e] += c.view(-1, D)
    for s in range(0, len(st_t), per):                          # the stems' wires and vias
        e = min(len(st_t), s + per)
        t = st_t[s:e]
        p = P[t].reshape(-1)
        f = st_f[s:e, None].expand(-1, D).reshape(-1)
        c = G.leg(tdir[t][:, None].expand(-1, D).reshape(-1), st_l[s:e, None].expand(-1, D).reshape(-1), p, f)
        c = c.min(1).values + G.via_cost * (p != f).double()
        cost.index_add_(0, t, c.view(-1, D))
    best, bi = cost[:, 1:].min(1)
    gain = cost[:, 0] - best
    shift = P.gather(1, (bi + 1)[:, None]).squeeze(1) - tpos
    win = (gain > 1e-6 * cost[:, 0].abs().clamp(min=1)) & (shift != 0) & torch.isfinite(best)
    # 4. a node in a winning horizontal and a winning vertical trunk: the smaller gain loses (a tie: the vertical)
    th, tv = gt[0], gt[1]
    both = (th >= 0) & (tv >= 0)
    both = both & win[th.clamp(min=0)] & win[tv.clamp(min=0)]
    gh, gv = gain[th.clamp(min=0)], gain[tv.clamp(min=0)]
    lose = torch.zeros(nT, dtype=torch.bool, device=dev)
    lose[tv[both & (gh >= gv)]] = True
    lose[th[both & (gh < gv)]] = True
    win = win & ~lose
    n_trunks, n_win = nT, int(win.sum())
    if not n_win:
        return empty, (n_trunks, 0)
    # new node positions; the nets with a shifted trunk: their edges with the moved nodes, and a stem per moved pin
    dy = torch.where((th >= 0) & win[th.clamp(min=0)], shift[th.clamp(min=0)], 0)
    dx = torch.where((tv >= 0) & win[tv.clamp(min=0)], shift[tv.clamp(min=0)], 0)
    X, Y = nx_ + dx, ny_ + dy
    net_sh = torch.zeros(int(nnet.max()) + 1, dtype=torch.bool, device=dev)
    net_sh[tnet[win]] = True
    eu, ev = torch.cat([hu, vu]), torch.cat([hv, vv])
    m = net_sh[nnet[eu]]
    eu, ev = eu[m], ev[m]
    mp = npin & ((dx != 0) | (dy != 0))
    E4 = torch.cat([torch.stack([X[eu], Y[eu], X[ev], Y[ev]], 1),
                    torch.stack([nx_[mp], ny_[mp], X[mp], Y[mp]], 1)])
    en = torch.cat([nnet[eu], nnet[mp]])
    E4, en = _d2h(E4), _d2h(en)
    gp, play, p_net, ok, drv, E, L, trees = pins
    nets = np.unique(en)
    pm = np.isin(p_net, nets)
    new, _ = trees(E4, en, gp[pm], play[pm], p_net[pm], ok[pm], np.asarray(drv, bool)[pm], E, nx, ny, L)
    new['nets'] = np.unique(new['net'])
    return new, (n_trunks, n_win)

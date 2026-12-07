"""instantgr: global routing with InstantGR's flow (S. Lin, L. Xiao, J. Liu, E. F. Y. Young, "InstantGR: Scalable GPU
parallelization for global routing", ICCAD 2024): CUGR 2.0's first two stages, each run once, on conflict-free
batches of nets, then CUGR 2.0's third: d.global_route(engine='instantgr').

The same inputs, trees and layer DP as attar.naive.cugr (whose building blocks it uses); the cost model cugr's with CUGR 2.0's
weights by default (via 8 x the lowest pitch / the tile, short 500 x the layer's pitch / the lowest's: 100x cugr's 5;
the best on the ISPD 2015 suite, experiments/cugr_baseline), the two then differing only in their flow, cugr's negotiated rip-up
and reroute and maze rounds against InstantGR's single passes; or InstantGR's own (cost='ispd24': the ISPD 2024
contest's exponential overflow cost, attar.naive.instantgr_cost).

1. Pattern routing: per net its tree (grt's), each edge an L-shape (or the straight wire), the layers by CUGR's DP;
   nets in conflict-free batches (no two nets of a batch near one gcell: their tree edges' boxes' borders, the gcells
   their L-shapes can use, disjoint), largest half perimeter first into the batches (a priority independent set per
   batch, as InstantGR's first fit), the batches routed in reverse (InstantGR's order), each against the demand of the
   ones before it.
2. DAG routing: the congestion view (a gcell edge with a layer of its direction used beyond capacity); the nets with
   a wire over an overflowing edge ripped up together, then routed again in conflict-free batches (largest first) on
   their routing DAGs with trunk detours (attar.naive.instantgr_dag: InstantGR's regions, ratio and tracks), the DP
   picking per net its tree. On CUDA one DAG of all the ripped nets (it depends on their trees and the congestion
   view only), its DP batch by batch in Triton kernels (attar.naive.instantgr_triton) without a host sync.
3. Maze routing (CUGR 2.0's third stage; InstantGR has none): the nets still over an overflowing edge ripped up
   together, then in conflict-free batches (smallest half perimeter first, CUGR 2.0's order) each net's tree by a
   maze on its sparsified grid over CUGR 2.0's wire cost view (attar.naive.instantgr_maze), then the layer DP on it;
   each batch against the routes of the ones before it.
"""
import time
from types import SimpleNamespace

import numpy as np
import torch

from .._d2h import numpy as _d2h
from ..route.router import GRT_ALPHA, _net_branches, _routes_from_3d, _setup, grt_pin_roles
from .cugr import _TRITON_DP, _Batch, _commit, _Grid3D, _h2d, _legs, _Solution, _trees
from .instantgr_dag import Dag


def _footprint(cx, cy, px, py, cnet):
    """Per tree edge (child (cx, cy), parent (px, py), net cnet) the gcells on its box's border: (net, x, y) of each."""
    x0, x1 = torch.minimum(cx, px), torch.maximum(cx, px)
    y0, y1 = torch.minimum(cy, py), torch.maximum(cy, py)
    out = []
    for lo_, hi_, fix, horiz in ((x0, x1, y0, True), (x0, x1, y1, True), (y0, y1, x0, False), (y0, y1, x1, False)):
        n = hi_ - lo_ + 1
        rep = torch.repeat_interleave(torch.arange(len(n), device=cx.device), n)
        t = lo_[rep] + torch.arange(len(rep), device=cx.device) - torch.repeat_interleave(torch.cumsum(n, 0) - n, n)
        out.append((cnet[rep], t, fix[rep]) if horiz else (cnet[rep], fix[rep], t))
    return tuple(torch.cat([o[i] for o in out]) for i in range(3))


def _batches(fp_net, fp_cell, rank, ncell, max_batches):
    """Conflict-free batches of nets 0..len(rank)-1 (rank: lower first; a permutation): per batch a priority
    independent set (a net joins when it has the lowest rank in every gcell of its footprint among the nets left); at
    most max_batches batches (the last takes the nets left). Returns per net its batch and the number of batches.
    By events: per gcell its nets by rank and the first of them left (its head); a net joins when it heads all its
    gcells, then each of them moves on to its next net (the work once per footprint entry, not once per batch)."""
    dev = rank.device
    n = len(rank)
    batch = torch.full((n,), -1, dtype=torch.long, device=dev)
    if not n:
        return batch, 0
    inv = torch.empty_like(rank); inv[rank] = torch.arange(n, device=dev)
    key = torch.unique(fp_cell.long() * n + rank[fp_net])          # (gcell, rank), distinct, sorted
    cell, net = key // n, inv[key % n]
    m = len(key)
    first = torch.ones(m, dtype=torch.bool, device=dev)
    first[1:] = cell[1:] != cell[:-1]
    size = torch.bincount(net, minlength=n)
    cnt = torch.bincount(net[first], minlength=n)                  # per net the gcells it heads
    o = torch.argsort(net, stable=True)                            # per net its entries (positions in key)
    ptr = torch.zeros(n + 1, dtype=torch.long, device=dev); ptr[1:] = torch.cumsum(size, 0)
    left = torch.ones(n, dtype=torch.bool, device=dev)
    nleft, nb = n, 0
    while nleft:
        if nb == max_batches - 1:
            batch[left] = nb
            return batch, nb + 1
        take = torch.nonzero(left & (cnt == size)).flatten()
        batch[take] = nb
        left[take] = False
        nleft -= len(take)
        nb += 1
        if not nleft:
            break
        ln = size[take]
        tot = int(ln.sum())
        if tot:
            e = o[torch.repeat_interleave(ptr[take] - torch.cat([ln.new_zeros(1), torch.cumsum(ln, 0)[:-1]]), ln)
                  + torch.arange(tot, device=dev)]                 # the taken nets' entries: heads all
            nx_ = e + 1
            ok = nx_ < m
            nx_ = nx_[ok]
            nx_ = nx_[~first[nx_]]                                 # (the next net of the same gcell)
            cnt.index_add_(0, net[nx_], torch.ones_like(nx_))
    return batch, nb


def global_route(d, pos=None, adjustment=None, layers=None, device=None, verbose=True, cost='cugr', wl=1.0,
                 via_cost=None, short_cost=None, slope=1.0, via_area=0.1, alpha=None, dag=True, detour=True, ratio=0.15, tracks=9,
                 maze=True, maze_interval=10, maze_slope=0.5, maze_cells=1 << 25, max_batches=1 << 20,
                 chunk=1 << 24):
    """Route every net of d at pos (default: its placement) with InstantGR's flow (see the module docstring). Returns
    (GlobalRoutes, stats) as attar.naive.cugr's: overflow_initial the 3D overflow after the pattern routing,
    overflow_dag after the DAG routing, seconds_2d the pattern routing, seconds_rrr the DAG routing, seconds_maze the
    maze routing; maze_best [the overflow after the DAG routing, after the maze];
    batches_pattern / batches_dag / batches_maze, nets_ripped (DAG, maze), nets_mazed, dag_regions / dag_shifts /
    dag_nets_shifted.
    cost: 'cugr' (cugr's: wl, via_cost, short_cost, slope, via_area as cugr's; 'default': cugr's defaults, 1.5 / 5.0;
    None: CUGR 2.0's, 8 x the lowest pitch / the tile / 500 x the layer's pitch / the lowest's; by default CUGR 2.0's
    both) or 'ispd24' (InstantGR's: attar.naive.instantgr_cost; via_cost / short_cost
    'default' or None: the ISPD 2024 benchmarks' weights, 0.8 / 1.0 gcells of wire; slope and via_area unused).
    alpha: as cugr's.
    detour: the DAG
    routing's trunk detours (False: the ripped up nets on their trees again); ratio / tracks: InstantGR's (the stems'
    growth at most ratio x the trunk's length; about `tracks` shifts per region); dag: the DAG routing stage at all.
    maze: the maze stage; maze_interval: the sparse grid's spacing (CUGR 2.0's 10); maze_slope: the wire cost view's
    logistic slope (CUGR 2.0's 0.5); maze_cells: sparse graph cells per maze launch at most (memory)."""
    t0 = time.time()
    dev = torch.device(device) if device is not None else d.device
    g, h3, v3, pt, gp, play, p_net, deg, ok, E = _setup(d, pos, adjustment, layers)
    lo0, hi0 = g['layers']
    lo = lo0 + 1
    tile, nx, ny = g['tile'], g['nx'], g['ny']
    L = hi0 + 1
    pitch = np.asarray(g.get('pitch', np.ones(L)), np.float64)
    p2 = float(pitch[lo0]) if pitch[lo0] > 0 else 1.0
    if cost == 'ispd24':
        from . import instantgr_cost
        via_cost = instantgr_cost.ISPD24_VIA if via_cost in (None, 'default') else via_cost
        short_cost = instantgr_cost.ISPD24_SHORT if short_cost in (None, 'default') else short_cost
    elif cost == 'cugr':
        via_cost = 1.5 if via_cost == 'default' else via_cost
        short_cost = 5.0 if short_cost == 'default' else short_cost
        if via_cost is None:
            via_cost = 8.0 * p2 / tile
        if short_cost is None:
            short_cost = 500.0 * pitch[:L] / p2
    else:
        raise ValueError("instantgr: cost is 'ispd24' or 'cugr', not %r" % (cost,))
    short_cost = np.broadcast_to(np.asarray(short_cost, np.float64), (L,)).copy()
    t_cap = time.time() - t0
    iterm, drv = grt_pin_roles(d)
    e, enet, n_flute = _net_branches(gp, p_net, deg, E, nx, ny, play=play, iterm=iterm, drv=drv, check=True,
                                     alpha=GRT_ALPHA if alpha is None else alpha)
    T, pnode = _trees(e, enet, gp, play, p_net, ok, drv, E, nx, ny, L)
    for k in ('x', 'y', 'parent', 'net'):
        T[k + '_t'] = torch.as_tensor(T[k], device=dev)
    nets = np.unique(T['net'])
    nptr = np.searchsorted(T['net'], np.arange(E + 1))          # (the trees are grouped by net)
    N = len(T['x'])
    hpwl = np.zeros(E, np.int64)
    if N:
        f = nptr[nets]
        hpwl[nets] = (np.maximum.reduceat(T['x'], f) - np.minimum.reduceat(T['x'], f)
                      + np.maximum.reduceat(T['y'], f) - np.minimum.reduceat(T['y'], f))
    t_tree = time.time() - t0
    G = (instantgr_cost.Grid if cost == 'ispd24' else _Grid3D)(g, h3, v3, dev, wl, via_cost, short_cost, slope,
                                                               via_area)
    G.pres = 0.0                                    # (no negotiation term)
    sol = _Solution(N, dev)
    st = {'alive': torch.ones(N, dtype=torch.bool, device=dev)}
    # T, alive and sol grow by appends (replace): buffers of doubling capacity, the arrays views of their first n;
    # per net its alive nodes, contiguous: nstart, nlen
    nstart, nlen = nptr[:-1].copy(), np.diff(nptr)
    T_NP, T_T, SOL = ('net', 'x', 'y', 'fl', 'fh', 'depth', 'parent'), ('x', 'y', 'parent', 'net'), \
        ('slo', 'shi', 'l1', 'l2', 'l3', 'typ', 'mid')
    buf = {'n': N, 'cap': N, 'np': {k: T[k] for k in T_NP}, 't': {k: T[k + '_t'] for k in T_T},
           'alive': st['alive'], 'sol': {k: getattr(sol, k) for k in SOL}}

    def _views():
        n = buf['n']
        for k in T_NP:
            T[k] = buf['np'][k][:n]
        for k in T_T:
            T[k + '_t'] = buf['t'][k][:n]
        st['alive'] = buf['alive'][:n]
        for k in SOL:
            setattr(sol, k, buf['sol'][k][:n])

    def _reserve(n1):
        if n1 <= buf['cap']:
            return
        c, n = max(n1, 2 * buf['cap']), buf['n']
        for k, v in buf['np'].items():
            w = np.zeros(c, v.dtype); w[:n] = v[:n]; buf['np'][k] = w
        for d_ in (buf['t'], buf['sol']):
            for k, v in d_.items():
                w = torch.zeros(c, dtype=v.dtype, device=dev); w[:n] = v[:n]; d_[k] = w
        w = torch.zeros(c, dtype=torch.bool, device=dev); w[:n] = buf['alive'][:n]; buf['alive'] = w
        buf['cap'] = c

    def net_nodes(sel):
        """The alive tree nodes of the nets sel, ascending."""
        sel = np.asarray(sel, np.int64)
        ln = nlen[sel]
        tot = int(ln.sum())
        if not tot:
            return np.zeros(0, np.int64)
        return np.sort(np.repeat(nstart[sel] - np.r_[0, np.cumsum(ln)[:-1]], ln) + np.arange(tot))

    def replace(nets_, new):
        """The nets nets_ get the trees new (net, x, y, fl, fh, parent (local), depth; host arrays): their old nodes
        die. Returns the new nodes' global indices (a tensor, in new's order)."""
        old = net_nodes(nets_)
        old_t = _h2d(old, dev)
        st['alive'][old_t] = False
        T['net'][old] = -1
        T['net_t'][old_t] = -1
        nlen[np.asarray(nets_, np.int64)] = 0
        new = {k: np.asarray(v, np.int64) for k, v in new.items() if k in T_NP}
        o = np.argsort(new['net'], kind='stable')                 # (each net's nodes contiguous)
        inv = np.empty_like(o); inv[o] = np.arange(len(o))       # (new node i at inv[i])
        if np.any(o != np.arange(len(o))):
            new = {k: v[o] for k, v in new.items()}
            new['parent'] = np.where(new['parent'] >= 0, inv[np.maximum(new['parent'], 0)], -1)
        n0, m = buf['n'], len(new['x'])
        _reserve(n0 + m)
        new['parent'] = np.where(new['parent'] >= 0, new['parent'] + n0, -1)
        for k in T_NP:
            buf['np'][k][n0:n0 + m] = new[k]
        upd = _h2d(np.concatenate([new[k] for k in T_T]), dev).view(len(T_T), -1)
        for k, v in zip(T_T, upd):
            buf['t'][k][n0:n0 + m] = v
        buf['alive'][n0:n0 + m] = True
        buf['n'] = n0 + m
        _views()
        if m:
            u, f, c = np.unique(new['net'], return_index=True, return_counts=True)
            nstart[u] = n0 + f; nlen[u] = c
        return n0 + _h2d(inv, dev)

    def route_trees(sel):
        """The nets sel on their present trees by the layer DP (L-shapes), committed."""
        nodes = net_nodes(sel)
        if not len(nodes):
            return
        G.costs()
        B = _Batch(G, T, nodes, 0, 0, chunk)
        B.run()
        sol.store(B, B.gidx)
        _commit(G, T, sol, B.gidx, 1)

    def batches(sel, largest_first=True):
        """Conflict-free batches of the nets sel (by their present trees), by half perimeter (largest first, or
        smallest): a list of net arrays."""
        if not len(sel):
            return []
        sel = sel[np.argsort(-hpwl[sel] if largest_first else hpwl[sel], kind='stable')]
        rank = torch.arange(len(sel), device=dev)
        r_of = torch.full((E,), -1, dtype=torch.long, device=dev)
        r_of[_h2d(sel, dev)] = rank                                  # net -> its place in sel
        nodes = _h2d(net_nodes(sel), dev)
        par = T['parent_t'][nodes]
        m = par >= 0
        c, p = nodes[m], par[m]
        fn, fx, fy = _footprint(T['x_t'][c], T['y_t'][c], T['x_t'][p], T['y_t'][p], r_of[T['net_t'][c]])
        b, nb = _batches(fn, fy * nx + fx, rank, nx * ny, max_batches)
        b = _d2h(b)
        o = np.argsort(b, kind='stable')
        ptr = np.searchsorted(b[o], np.arange(nb + 1))
        return [sel[o[ptr[i]:ptr[i + 1]]] for i in range(nb)]

    def bad_nets():
        """The nets with a wire over an edge used beyond capacity, ascending."""
        idx = torch.nonzero(st['alive']).flatten()
        if dev.type == 'cuda' and _TRITON_DP:
            from . import cugr_triton
            bad = torch.zeros(E, dtype=torch.uint8, device=dev)
            bad.scatter_reduce_(0, T['net_t'][idx], cugr_triton.over(G, T, sol, idx).to(torch.uint8), 'amax')
            return torch.nonzero(bad).flatten().cpu().numpy()
        OP = G.over_prefix()
        legs, _, _ = _legs(T, sol, idx, dev)
        bad = torch.zeros(len(T['x']), dtype=torch.bool, device=dev)
        for hz, line, a, b, lay, ii in legs:
            bad[ii] |= G.legs_over(hz, line, a, b, lay, OP) > 0
        return np.unique(T['net'][_d2h(bad)])

    def clock():
        if dev.type == 'cuda':
            torch.cuda.synchronize(dev)
        return time.time()

    # 1. pattern routing: L-shapes, conflict-free batches routed in reverse
    bl = batches(nets)
    for sel in reversed(bl):
        route_trees(sel)
    t_2d = clock() - t0
    ov0 = G.overflow()[0]
    # 2. DAG routing of the nets over an overflowing edge, all ripped up first
    t_ = clock()
    stats_dag = dict(regions=0, shifts=0, shifted=0, batches=0, ripped=0)
    if ov0 > 0 and dag:
        ch, cv = (G.dh > G.ch).any(0), (G.dv > G.cv).any(0)
        CPH = torch.cat([torch.zeros(ny, 1, device=dev), ch.float().cumsum(1)], 1)
        CPV = torch.cat([torch.zeros(nx, 1, device=dev), cv.T.float().cumsum(1)], 1)
        of = bad_nets()
        stats_dag['ripped'] = len(of)
        _commit(G, T, sol, _h2d(net_nodes(of), dev), -1)
        bd = batches(of)
        stats_dag['batches'] = len(bd)
        acc = []                    # picked trees (device), into T at the end (T unchanged till then)

        def dag_of(nodes):
            gi = _h2d(nodes, dev)
            par = T['parent_t'][gi]
            lp = torch.where(par >= 0, torch.searchsorted(gi, par.clamp(min=0)), -1)
            fl = torch.as_tensor(T['fl'][nodes], device=dev); fh = torch.as_tensor(T['fh'][nodes], device=dev)
            D = Dag(T['x_t'][gi], T['y_t'][gi], fl, fh, lp, CPH if detour else CPH * 0, CPV if detour else CPV * 0,
                    nx, ny, L, ratio, tracks)
            stats_dag['regions'] += D.nR; stats_dag['shifts'] += D.nshift
            return D, gi

        def picked(D, gi, r):
            pk = torch.nonzero(r['picked']).flatten()
            newid = torch.full((D.N,), -1, dtype=torch.long, device=dev)
            newid[pk] = torch.arange(len(pk), device=dev)
            acc.append((T['net_t'][gi[D.orig[pk]]], pk >= len(gi), D.X[pk], D.Y[pk], D.FL[pk], D.FH[pk],
                        torch.where(r['parent'][pk] >= 0, newid[r['parent'][pk].clamp(min=0)], -1),
                        r['slo'][pk], r['shi'][pk], r['l1'][pk], r['l2'][pk], r['lay'][pk], r['typ'][pk], r['mid'][pk]))
        if dev.type == 'cuda' and _TRITON_DP:
            # one DAG of all the ripped nets (it depends on their trees and the congestion view only), routed batch
            # by batch on the device (attar.naive.instantgr_triton)
            from .instantgr_triton import DagRun
            D, gi = dag_of(net_nodes(of))
            bn = np.full(E, -1, np.int64)
            for i, sel in enumerate(bd):
                bn[sel] = i
            R = DagRun(D, _h2d(bn, dev)[T['net_t'][gi[D.orig]]], len(bd))
            for i in range(len(bd)):
                G.costs()
                R.route(i, G, commit=True)
            picked(D, gi, R.result())
        else:
            for sel in bd:
                D, gi = dag_of(net_nodes(sel))
                G.costs()
                r = D.run(G, chunk)
                picked(D, gi, r)
                pk = torch.nonzero(r['picked']).flatten()
                _commit(G, {'parent_t': r['parent'], 'x_t': D.X, 'y_t': D.Y},
                        SimpleNamespace(typ=r['typ'], mid=r['mid'], l1=r['l1'], l2=r['l2'], l3=r['lay']), pk, 1)
        if acc:
            # the new trees of all the batches: their nets' old nodes die
            off = torch.as_tensor(np.r_[0, np.cumsum([len(a[0]) for a in acc])[:-1]], device=dev)
            cols = [torch.cat([a[k] for a in acc]) for k in range(len(acc[0]))]
            ln = torch.as_tensor([len(a[0]) for a in acc], device=dev)
            onet, moved, X_, Y_, FL_, FH_, p_new = cols[:7]
            p_new = torch.where(p_new >= 0, p_new + torch.repeat_interleave(off, ln), -1)
            if bool(moved.any()):
                stats_dag['shifted'] = int(torch.unique(onet[moved]).numel())
            # depths by pointer jumping
            dep = (p_new >= 0).long(); anc = p_new.clone()
            while bool((anc >= 0).any()):
                a = anc >= 0
                ac = anc.clamp(min=0)
                dep = torch.where(a, dep + dep[ac], dep)
                anc = torch.where(a, anc[ac], -1)
            new = {k: _d2h(v) for k, v in (('net', onet), ('x', X_), ('y', Y_), ('fl', FL_), ('fh', FH_),
                                           ('parent', p_new), ('depth', dep))}
            ni = replace(of, new)
            sol.slo[ni], sol.shi[ni], sol.l1[ni], sol.l2[ni], sol.l3[ni], sol.typ[ni], sol.mid[ni] = cols[7:]
    t_dag = clock() - t_
    o_dag = G.overflow()[0]
    # 3. maze routing on the sparsified grid of the nets still over an overflowing edge, all ripped up first
    t_ = clock()
    stats_maze = dict(ripped=0, batches=0, mazed=0)
    if maze and o_dag > 0:
        from .instantgr_maze import sparse_maze_trees, wire_cost_view
        if cost == 'ispd24':
            wire_cost_view = lambda G, _: instantgr_cost.wire_cost_view(G)  # noqa: E731
        of = bad_nets()
        stats_maze['ripped'] = len(of)
        _commit(G, T, sol, _h2d(net_nodes(of), dev), -1)
        bm = batches(of, largest_first=False)                   # (CUGR 2.0's order: smallest first)
        stats_maze['batches'] = len(bm)
        count = 0
        for sel in bm:
            eh, ev = wire_cost_view(G, maze_slope)
            nodes = net_nodes(sel)
            nn = T['net'][nodes]
            o = np.argsort(nn, kind='stable')
            nodes, nn = nodes[o], nn[o]
            bnd = np.r_[0, np.flatnonzero(np.diff(nn)) + 1, len(nn)]
            jobs = []
            for j in range(len(bnd) - 1):
                idx = nodes[bnd[j]:bnd[j + 1]]
                pins = idx[T['fl'][idx] <= T['fh'][idx]]
                root = idx[T['parent'][idx] < 0][0]
                pins = np.r_[root, pins[pins != root]]
                jobs.append((int(nn[bnd[j]]), count + j, T['x'][pins], T['y'][pins], T['fl'][pins], T['fh'][pins]))
            count += len(jobs)
            new = sparse_maze_trees(G, eh, ev, jobs, via_cost, L, maze_interval, maze_cells)
            stats_maze['mazed'] += len(new['nets'])
            if len(new['x']):
                replace(new['nets'], new)
                route_trees(new['nets'])
            rest = np.setdiff1d(sel, new['nets'])
            if len(rest):
                route_trees(rest)                               # (no maze tree: back on the old one)
    t_maze = clock() - t_
    o3, o2, _ = G.overflow()
    alive = st['alive']
    t_la = time.time() - t0
    # routes: legs and via stacks (as cugr's)
    all_idx = torch.nonzero(alive).flatten()
    legs, bends, idx = _legs(T, sol, all_idx, dev)
    pl_net, pl = [], []
    netv = torch.as_tensor(T['net'], device=dev)
    for hz, line, a, b, lay, ii in legs:
        m = a != b
        hz, line, a, b, lay, ii = hz[m], line[m], a[m], b[m], lay[m], ii[m]
        x0 = torch.where(hz, a, line); y0 = torch.where(hz, line, a)
        x1 = torch.where(hz, b, line); y1 = torch.where(hz, line, b)
        pl.append(torch.stack([x0, y0, lay + 1, x1, y1, lay + 1], 1)); pl_net.append(netv[ii])
    l1, l2, l3 = sol.l1[idx], sol.l2[idx], sol.l3[idx]
    sp = [torch.stack([netv[all_idx], T['x_t'][all_idx], T['y_t'][all_idx], sol.slo[all_idx], sol.shi[all_idx]], 1),
          torch.stack([netv[idx], bends[0][0], bends[0][1], torch.minimum(l1, l2), torch.maximum(l1, l2)], 1),
          torch.stack([netv[idx], bends[1][0], bends[1][1], torch.minimum(l2, l3), torch.maximum(l2, l3)], 1)]
    sp = _d2h(torch.cat(sp))
    nv = sp[:, 4] - sp[:, 3]
    rep = np.repeat(np.arange(len(sp)), nv)
    stp = np.arange(len(rep)) - np.repeat(np.cumsum(nv) - nv, nv)
    vias = np.stack([sp[rep, 0], sp[rep, 1], sp[rep, 2], sp[rep, 3] + stp + 1], 1)
    planar = _d2h(torch.cat(pl)) if pl else np.zeros((0, 6), np.int64)
    br_net = _d2h(torch.cat(pl_net)) if pl_net else np.zeros(0, np.int64)
    rt, routed = _routes_from_3d(d, br_net, planar, pt, gp, play, p_net, ok, E, g, lo, vias=vias,
                                 source='attar.naive.instantgr')
    routed |= np.isin(np.arange(E), nets)
    if dev.type == 'cuda':
        torch.cuda.synchronize(dev)
    stats = {'wirelength_um': rt.wirelength(tile), 'vias': rt.vias(), 'branches': len(e),
             'nets_routed': int(routed.sum()), 'overflow_initial': ov0, 'overflow_2d': o2, 'overflow_3d': o3,
             'iterations': 0, 'la_rounds': 0, 'seconds': time.time() - t0, 'seconds_capacity': t_cap,
             'seconds_tree': t_tree - t_cap, 'seconds_2d': t_2d - t_tree, 'seconds_layers': t_la - t_2d,
             'seconds_rrr': t_dag, 'seconds_maze': t_maze, 'seconds_maze_layers': 0.0,
             'tile': tile, 'grid': (nx, ny), 'incremental': False, 'nets_rerouted': int((deg >= 2).sum()),
             'trees_flute': n_flute, 'engine': 'instantgr', 'cost': cost, 'maze_best': [int(o_dag), int(o3)],
             'maze_seconds': [round(t_maze, 2)],
             'overflow_dag': int(o_dag), 'batches_maze': stats_maze['batches'], 'nets_mazed': [stats_maze['mazed']],
             'tree_nodes': int(len(all_idx)), 'batches_pattern': len(bl), 'batches_dag': stats_dag['batches'],
             'nets_ripped': [stats_dag['ripped'], stats_maze['ripped']], 'dag_regions': stats_dag['regions'],
             'dag_shifts': stats_dag['shifts'], 'dag_nets_shifted': stats_dag['shifted'],
             'seconds_routes': time.time() - t0 - t_la}
    if verbose:
        print('  instantgr: %d nets, %d / %d / %d batches, overflow 3D %d after the pattern routing, %d after the DAG '
              'routing (%d nets ripped up, %d regions, %d nets shifted), %d after the maze (%d nets ripped up), '
              'WL %d um, %d vias, %.2fs (pattern %.2f, DAG %.2f, maze %.2f)'
              % (stats['nets_routed'], len(bl), stats_dag['batches'], stats_maze['batches'], ov0, o_dag,
                 stats_dag['ripped'], stats_dag['regions'], stats_dag['shifted'], o3, stats_maze['ripped'],
                 stats['wirelength_um'], stats['vias'], stats['seconds'], t_2d - t_tree, t_dag, t_maze))
    return rt, stats

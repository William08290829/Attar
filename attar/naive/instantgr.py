"""instantgr: global routing with InstantGR's flow (S. Lin, L. Xiao, J. Liu, E. F. Y. Young, "InstantGR: Scalable GPU
parallelization for global routing", ICCAD 2024): CUGR 2.0's first two stages, each run once, on conflict-free
batches of nets: d.global_route(engine='instantgr').

The same inputs, trees, cost model and layer DP as attar.naive.cugr (whose building blocks it uses), so that the two
differ only in their flow: cugr's negotiated rip-up and reroute and maze rounds against InstantGR's single passes.

1. Pattern routing: per net its tree (grt's), each edge an L-shape (or the straight wire), the layers by CUGR's DP;
   nets in conflict-free batches (no two nets of a batch near one gcell: their tree edges' boxes' borders, the gcells
   their L-shapes can use, disjoint), largest half perimeter first into the batches (a priority independent set per
   batch, as InstantGR's first fit), the batches routed in reverse (InstantGR's order), each against the demand of the
   ones before it.
2. DAG routing: the congestion view (a gcell edge with a layer of its direction used beyond capacity); the nets with
   a wire over an overflowing edge ripped up together, then routed again in conflict-free batches (largest first) on
   their routing DAGs with trunk detours (attar.naive.instantgr_dag: InstantGR's regions, ratio and tracks), the DP
   picking per net its tree.
Not yet: CUGR 2.0's third stage (maze routing on a sparsified grid).
"""
import time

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
    """Conflict-free batches of nets 0..len(rank)-1 (rank: lower first): per batch a priority independent set (a net
    joins when it has the lowest rank in every gcell of its footprint among the nets left); at most max_batches
    batches (the last takes the nets left). Returns per net its batch and the number of batches."""
    dev = rank.device
    n = len(rank)
    batch = torch.full((n,), -1, dtype=torch.long, device=dev)
    en, ec = fp_net, fp_cell
    left = torch.ones(n, dtype=torch.bool, device=dev)
    big = torch.iinfo(torch.long).max
    nb = 0
    while bool(left.any()):
        if nb == max_batches - 1:
            batch[left] = nb
            return batch, nb + 1
        cm = torch.full((ncell,), big, dtype=torch.long, device=dev).scatter_reduce(0, ec, rank[en], 'amin')
        bad = torch.zeros(n, dtype=torch.bool, device=dev)
        bad[en[cm[ec] != rank[en]]] = True
        take = left & ~bad
        batch[take] = nb
        left &= ~take
        m = ~take[en]
        en, ec = en[m], ec[m]
        nb += 1
    return batch, nb


def global_route(d, pos=None, adjustment=None, layers=None, device=None, verbose=True, wl=1.0, via_cost=1.5,
                 short_cost=5.0, slope=1.0, via_area=0.1, alpha=None, detour=True, ratio=0.15, tracks=9,
                 max_batches=1 << 20, chunk=1 << 24):
    """Route every net of d at pos (default: its placement) with InstantGR's flow (see the module docstring). Returns
    (GlobalRoutes, stats) as attar.naive.cugr's: overflow_initial the 3D overflow after the pattern routing,
    maze_best [the overflow after the DAG routing] (no maze), seconds_2d the pattern routing, seconds_rrr the DAG
    routing; batches_pattern / batches_dag, nets_ripped, dag_regions / dag_shifts / dag_nets_shifted.
    The cost model's parameters (wl, via_cost, short_cost, slope, via_area) and alpha: as cugr's. detour: the DAG
    routing's trunk detours (False: the ripped up nets on their trees again); ratio / tracks: InstantGR's (the stems'
    growth at most ratio x the trunk's length; about `tracks` shifts per region)."""
    t0 = time.time()
    dev = torch.device(device) if device is not None else d.device
    g, h3, v3, pt, gp, play, p_net, deg, ok, E = _setup(d, pos, adjustment, layers)
    lo0, hi0 = g['layers']
    lo = lo0 + 1
    tile, nx, ny = g['tile'], g['nx'], g['ny']
    L = hi0 + 1
    pitch = np.asarray(g.get('pitch', np.ones(L)), np.float64)
    p2 = float(pitch[lo0]) if pitch[lo0] > 0 else 1.0
    if via_cost is None:
        via_cost = 8.0 * p2 / tile
    if short_cost is None:
        short_cost = 500.0 * pitch[:L] / p2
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
    G = _Grid3D(g, h3, v3, dev, wl, via_cost, short_cost, slope, via_area)
    G.pres = 0.0                                    # (CUGR 2.0's cost: no negotiation term)
    sol = _Solution(N, dev)
    alive = torch.ones(N, dtype=torch.bool, device=dev)

    def tree_nodes(sel):
        """The original tree nodes of the nets sel (ascending; nets not yet given a new tree)."""
        sel = np.sort(sel)
        a, b = nptr[sel], nptr[sel + 1]
        ln = b - a
        return np.repeat(a - np.r_[0, np.cumsum(ln)[:-1]], ln) + np.arange(int(ln.sum()))

    def batches(sel):
        """Conflict-free batches of the nets sel, largest half perimeter first: a list of net arrays."""
        if not len(sel):
            return []
        sel = sel[np.argsort(-hpwl[sel], kind='stable')]
        rank = torch.arange(len(sel), device=dev)
        r_of = torch.full((E,), -1, dtype=torch.long, device=dev)
        r_of[_h2d(sel, dev)] = rank                                  # net -> its place in sel
        nodes = _h2d(tree_nodes(sel), dev)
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
        idx = torch.nonzero(alive).flatten()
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
        nodes = tree_nodes(sel)
        G.costs()
        B = _Batch(G, T, nodes, 0, 0, chunk)
        B.run()
        sol.store(B, B.gidx)
        _commit(G, T, sol, B.gidx, 1)
    t_2d = clock() - t0
    ov0 = G.overflow()[0]
    # 2. DAG routing of the nets over an overflowing edge, all ripped up first
    t_ = clock()
    stats_dag = dict(regions=0, shifts=0, shifted=0, batches=0, ripped=0)
    if ov0 > 0:
        ch, cv = (G.dh > G.ch).any(0), (G.dv > G.cv).any(0)
        CPH = torch.cat([torch.zeros(ny, 1, device=dev), ch.float().cumsum(1)], 1)
        CPV = torch.cat([torch.zeros(nx, 1, device=dev), cv.T.float().cumsum(1)], 1)
        of = bad_nets()
        stats_dag['ripped'] = len(of)
        _commit(G, T, sol, _h2d(tree_nodes(of), dev), -1)
        bd = batches(of)
        stats_dag['batches'] = len(bd)
        for sel in bd:
            nodes = tree_nodes(sel)
            n = len(nodes)
            gi = _h2d(nodes, dev)
            par = T['parent_t'][gi]
            lp = torch.where(par >= 0, torch.searchsorted(gi, par.clamp(min=0)), -1)
            fl = torch.as_tensor(T['fl'][nodes], device=dev); fh = torch.as_tensor(T['fh'][nodes], device=dev)
            G.costs()
            D = Dag(T['x_t'][gi], T['y_t'][gi], fl, fh, lp, CPH if detour else CPH * 0, CPV if detour else CPV * 0,
                    nx, ny, L, ratio, tracks)
            r = D.run(G, chunk)
            stats_dag['regions'] += D.nR; stats_dag['shifts'] += D.nshift
            # the picked trees: new nodes of their nets (the old ones die)
            pk = torch.nonzero(r['picked']).flatten()
            onet = T['net_t'][gi[D.orig[pk]]]
            o = torch.argsort(onet, stable=True)
            pk, onet = pk[o], onet[o]
            moved = pk >= n                                           # (a copy or a pin's leaf)
            if bool(moved.any()):
                stats_dag['shifted'] += int(torch.unique(onet[moved]).numel())
            n0 = len(T['x'])
            newid = torch.full((D.N,), -1, dtype=torch.long, device=dev)
            newid[pk] = n0 + torch.arange(len(pk), device=dev)
            p_new = torch.where(r['parent'][pk] >= 0, newid[r['parent'][pk].clamp(min=0)], -1)
            depth = torch.zeros(len(pk), dtype=torch.long, device=dev)
            anc = p_new.clone()
            while bool((anc >= 0).any()):
                a = anc >= 0
                depth += a.long()
                anc = torch.where(a, p_new[(anc - n0).clamp(min=0)], -1)
            alive[gi] = False
            T['net'][nodes] = -1
            T['net_t'][gi] = -1
            new = {'net': onet, 'x': D.X[pk], 'y': D.Y[pk], 'fl': D.FL[pk], 'fh': D.FH[pk], 'parent': p_new,
                   'depth': depth}
            host = {k: _d2h(v) for k, v in new.items()}
            for k in ('net', 'x', 'y', 'fl', 'fh', 'depth', 'parent'):
                T[k] = np.concatenate([T[k], host[k]])
            for k in ('x', 'y', 'parent', 'net'):
                T[k + '_t'] = torch.cat([T[k + '_t'], new[k]])
            alive = torch.cat([alive, torch.ones(len(pk), dtype=torch.bool, device=dev)])
            sol.grow(len(T['x']))
            ni = n0 + torch.arange(len(pk), device=dev)
            sol.slo[ni], sol.shi[ni] = r['slo'][pk], r['shi'][pk]
            sol.l1[ni], sol.l2[ni], sol.l3[ni] = r['l1'][pk], r['l2'][pk], r['lay'][pk]
            sol.typ[ni], sol.mid[ni] = r['typ'][pk], r['mid'][pk]
            _commit(G, T, sol, ni, 1)
    t_dag = clock() - t_
    o3, o2, _ = G.overflow()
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
             'seconds_rrr': t_dag, 'seconds_maze': 0.0, 'seconds_maze_layers': 0.0,
             'tile': tile, 'grid': (nx, ny), 'incremental': False, 'nets_rerouted': int((deg >= 2).sum()),
             'trees_flute': n_flute, 'engine': 'instantgr', 'maze_best': [int(o3)], 'maze_seconds': [],
             'tree_nodes': int(len(all_idx)), 'batches_pattern': len(bl), 'batches_dag': stats_dag['batches'],
             'nets_ripped': [stats_dag['ripped']], 'dag_regions': stats_dag['regions'],
             'dag_shifts': stats_dag['shifts'], 'dag_nets_shifted': stats_dag['shifted'],
             'seconds_routes': time.time() - t0 - t_la}
    if verbose:
        print('  instantgr: %d nets, %d + %d batches, overflow 3D %d after the pattern routing, %d after the DAG '
              'routing (%d nets ripped up, %d regions, %d nets shifted), WL %d um, %d vias, %.2fs'
              % (stats['nets_routed'], len(bl), stats_dag['batches'], ov0, o3, stats_dag['ripped'],
                 stats_dag['regions'], stats_dag['shifted'], stats['wirelength_um'], stats['vias'], stats['seconds']))
    return rt, stats

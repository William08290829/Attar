"""instantgr: global routing with InstantGR's flow, its 2.0 version (L. Xiao, S. Lin, J. Liu, Q. Duan, T.-Y. Ho,
E. F. Y. Young, "InstantGR: Scalable GPU parallelization for 3-D global routing", IEEE TCAD 45(1), 2026; the 1.0
version: S. Lin, L. Xiao, J. Liu, E. F. Y. Young, ICCAD 2024): CUGR 2.0's first two stages, each run once, on
conflict-free batches of nets: d.global_route(engine='instantgr').

The same inputs, trees and layer DP as attar.algo.cugr (whose building blocks it uses); the cost model cugr's with CUGR
2.0's weights by default (via 8 x the lowest pitch / the tile, short 500 x the layer's pitch / the lowest's: 100x
cugr's 5; the best on the ISPD 2015 suite, experiments/instantgr), the two then differing only in their flow, cugr's
negotiated rip-up and reroute and maze rounds against InstantGR's single passes; or InstantGR's own (cost='ispd24':
the ISPD 2024 contest's exponential overflow cost, attar.algo.instantgr_cost).

0. Nets of more than 12 pins split into subnets (InstantGR 2.0's): each net's tree cut at pin gcells into pieces of
   about 12 pins, a cut pin in both pieces (the root of one, a leaf of the other); the pieces are routed as nets of
   their own (split: the pins per piece; 0: off).
1. Pattern routing: per (sub)net its tree (grt's), each edge an L-shape (or the straight wire), the layers by CUGR's
   DP; nets in conflict-free batches (InstantGR 2.0's: the horizontal and the vertical segments of their routing
   graphs, here the L-shapes of the tree edges, disjoint by direction; largest half perimeter first, each net into
   the first batch without a conflict), the batches routed in reverse (InstantGR's order), each against the demand of
   the ones before it.
2. DAG routing: the congestion view (a gcell edge with a layer of its direction used beyond capacity); the nets with
   a wire over an overflowing edge ripped up together, then routed again in conflict-free batches (by the segments of
   their routing DAGs) on their routing DAGs with trunk detours (attar.algo.instantgr_dag: InstantGR's regions, ratio
   and tracks), the DP picking per net its tree; each leg of a link may change its layer once (InstantGR 2.0's
   flexible layer transition, attar.algo.instantgr_flt; flt=False: off), a change becoming a tree node. On CUDA one
   DAG of all the ripped nets (it depends on their trees and the congestion view only), its DP batch by batch in
   Triton kernels (attar.algo.instantgr_triton) without a host sync.
"""
import time
from types import SimpleNamespace

import numpy as np
import torch

from .._d2h import numpy as _d2h
from ..eval.route.router import GRT_ALPHA, _net_branches, _routes_from_3d, _setup, grt_pin_roles
from .cugr import _TRITON_DP, _Batch, _commit, _Grid3D, _h2d, _legs, _Solution, _trees
from .instantgr_dag import Dag


def _footprint(cx, cy, px, py, cnet, nx, ny):
    """Per edge (child (cx, cy), parent (px, py), net cnet) the gcells of its L-shapes' segments, by direction
    (InstantGR 2.0's routing graph segments): its box's horizontal sides (rows y0, y1 over x0..x1) where it spans
    columns, its vertical sides (columns x0, x1 over y0..y1) where it spans rows. Returns (net, key): key y nx + x on
    a horizontal segment, nx ny + x ny + y on a vertical one."""
    x0, x1 = torch.minimum(cx, px), torch.maximum(cx, px)
    y0, y1 = torch.minimum(cy, py), torch.maximum(cy, py)
    hs, vs = x1 > x0, y1 > y0
    dv = vs & hs                                    # (a second side only where the box has two)
    out_n, out_k = [], []
    for m, lo_, hi_, fix, horiz in ((hs, x0, x1, y0, True), (hs & vs, x0, x1, y1, True),
                                    (vs, y0, y1, x0, False), (dv, y0, y1, x1, False)):
        i = torch.nonzero(m).flatten()
        n = hi_[i] - lo_[i] + 1
        rep = torch.repeat_interleave(i, n)
        t = lo_[rep] + torch.arange(len(rep), device=cx.device) - torch.repeat_interleave(torch.cumsum(n, 0) - n, n)
        out_n.append(cnet[rep])
        out_k.append(fix[rep] * nx + t if horiz else nx * ny + fix[rep] * ny + t)
    return torch.cat(out_n), torch.cat(out_k)


def _batches(fp_net, fp_key, rank, max_batches):
    """Conflict-free batches of nets 0..len(rank)-1 (rank: lower first; a permutation; fp_net, fp_key: the nets'
    footprints): each net into the first batch with no net of the same key (InstantGR's batch generation, first fit
    in rank order), at most max_batches batches (the last takes the nets left). Returns per net its batch and the
    number of batches. A batch at a time by InstantGR 2.0's commit-check rounds: the nets left commit their keys, a
    key to its lowest rank; a net holding all its keys joins the batch, a net sharing a key with one that joined is
    out of it; until no net is left for the batch (the same batches as first fit)."""
    dev = rank.device
    n = len(rank)
    batch = torch.full((n,), -1, dtype=torch.long, device=dev)
    if not n:
        return batch, 0
    u = torch.unique(fp_key.long() * n + fp_net)                   # (key, net) pairs, distinct
    key, net = torch.unique(u // n, return_inverse=True)[1], u % n
    C = int(key.max()) + 1 if len(key) else 0
    r = rank[net]
    left = torch.ones(n, dtype=torch.bool, device=dev)
    nb = 0
    while bool(left.any()):
        if nb == max_batches - 1:
            batch[left] = nb
            return batch, nb + 1
        m = left[net]
        k_, v_, r_ = key[m], net[m], r[m]                            # the entries of the nets left
        key, net, r = k_, v_, r_
        cand = left.clone()
        used = torch.zeros(C, dtype=torch.bool, device=dev)
        ck, cv, cr = k_, v_, r_
        while True:
            head = torch.full((C,), n, dtype=torch.long, device=dev).scatter_reduce(0, ck, cr, 'amin')
            lose = torch.zeros(n, dtype=torch.bool, device=dev)
            lose[cv[head[ck] != cr]] = True
            win = cand & ~lose
            batch[win] = nb
            left &= ~win
            cand &= ~win
            used[ck[win[cv]]] = True
            out = torch.zeros(n, dtype=torch.bool, device=dev)
            out[cv[used[ck]]] = True
            cand &= ~out
            if not bool(cand.any()):
                break
            m = cand[cv]
            ck, cv, cr = ck[m], cv[m], cr[m]
        nb += 1
    return batch, nb


def _split(T, E, k):
    """The trees of T (as cugr._trees': grouped by net, parents global, depths) cut into pieces of about k pins:
    bottom up, a pin gcell (not a root) whose part below it holds k pins or more starts a piece there (a copy of its
    node, the piece's root; the node stays in the part above, a leaf). Only nets of more than k pins. Returns the
    pieces' trees (grouped by piece) and per piece its net."""
    net, parent, depth = T['net'], T['parent'], T['depth']
    N = len(net)
    pin = T['fl'] <= T['fh']
    big = np.bincount(net[pin], minlength=E) > k
    cnt = pin.astype(np.int64)
    cut = np.zeros(N, bool)
    order = np.argsort(-depth, kind='stable')
    ds = depth[order]
    bnd = np.r_[0, np.flatnonzero(np.diff(ds)) + 1, N]
    for i in range(len(bnd) - 1):
        v = order[bnd[i]:bnd[i + 1]]
        v = v[parent[v] >= 0]
        if not len(v):
            continue
        c = pin[v] & big[net[v]] & (cnt[v] >= k)
        cut[v[c]] = True
        np.add.at(cnt, parent[v], np.where(c, 1, cnt[v]))
    cv = np.flatnonzero(cut)
    if not len(cv):
        return T, np.arange(E), E
    m = len(cv)
    cp = np.full(N, -1, np.int64); cp[cv] = N + np.arange(m)     # node -> its copy
    par = np.concatenate([np.where((parent >= 0) & cut[np.maximum(parent, 0)], cp[np.maximum(parent, 0)], parent),
                          np.full(m, -1, np.int64)])
    cat = lambda a, b: np.concatenate([a, b])  # noqa: E731
    x, y, fl, fh, nt = (cat(T[q], T[q][cv]) for q in ('x', 'y', 'fl', 'fh', 'net'))
    dep = cat(depth, depth[cv])
    up = np.where(par >= 0, par, np.arange(N + m))
    while True:                                 # (the top of each node's piece by pointer jumping)
        nu = up[up]
        if np.array_equal(nu, up):
            break
        up = nu
    tops = np.flatnonzero(par < 0)
    tops = tops[np.lexsort((tops, nt[tops]))]                  # (pieces grouped by net)
    pid = np.empty(N + m, np.int64); pid[tops] = np.arange(len(tops))
    piece = pid[up]
    o = np.lexsort((dep, piece))
    inv = np.empty_like(o); inv[o] = np.arange(len(o))
    par = par[o]
    out = {'net': piece[o], 'x': x[o], 'y': y[o], 'fl': fl[o], 'fh': fh[o],
           'parent': np.where(par >= 0, inv[np.maximum(par, 0)], -1), 'depth': (dep - dep[up])[o]}
    return out, nt[tops], len(tops)


def global_route(d, pos=None, adjustment=None, layers=None, device=None, verbose=True, cost='cugr', wl=1.0,
                 via_cost=None, short_cost=None, slope=1.0, via_area=0.1, alpha=None, dag=True, detour=True, ratio=0.15,
                 tracks=9, flt=True, split=12, max_batches=1 << 20, chunk=1 << 24):
    """Route every net of d at pos (default: its placement) with InstantGR's flow (see the module docstring). Returns
    (GlobalRoutes, stats) as attar.algo.cugr's: overflow_initial the 3D overflow after the pattern routing,
    overflow_dag (= overflow_3d) after the DAG routing, seconds_2d the pattern routing, seconds_rrr the DAG routing;
    subnets (the routed pieces of nets), batches_pattern / batches_dag, nets_ripped (subnets), dag_regions /
    dag_shifts / dag_nets_shifted, flt_changes (legs changing a layer).
    split: the pins per subnet (nets of more than split pins cut into pieces; 0 or None: off; InstantGR 2.0's 12).
    flt: InstantGR 2.0's flexible layer transition in the DAG routing.
    cost: 'cugr' (cugr's: wl, via_cost, short_cost, slope, via_area as cugr's; 'default': cugr's defaults, 1.5 / 5.0;
    None: CUGR 2.0's, 8 x the lowest pitch / the tile / 500 x the layer's pitch / the lowest's; by default CUGR 2.0's
    both) or 'ispd24' (InstantGR's: attar.algo.instantgr_cost; via_cost / short_cost
    'default' or None: the ISPD 2024 benchmarks' weights, 0.8 / 1.0 gcells of wire; slope and via_area unused).
    alpha: as cugr's.
    detour: the DAG
    routing's trunk detours (False: the ripped up nets on their trees again); ratio / tracks: InstantGR's (the stems'
    growth at most ratio x the trunk's length; about `tracks` shifts per region); dag: the DAG routing stage at all.
    max_batches: batches per stage at most (the last takes the nets left)."""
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
    E0 = E
    if split:
        T, owner, E = _split(T, E0, int(split))     # (from here on the pieces are the nets; owner: their nets)
    else:
        owner = np.arange(E0)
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

    def batches(sel, edges=None):
        """Conflict-free batches of the nets sel by half perimeter, largest first (their present trees' edges, or
        edges: (child x, y, parent x, y, net) of their routing DAGs): a list of net arrays."""
        if not len(sel):
            return []
        sel = sel[np.argsort(-hpwl[sel], kind='stable')]
        rank = torch.arange(len(sel), device=dev)
        r_of = torch.full((E,), -1, dtype=torch.long, device=dev)
        r_of[_h2d(sel, dev)] = rank                                  # net -> its place in sel
        if edges is None:
            nodes = _h2d(net_nodes(sel), dev)
            par = T['parent_t'][nodes]
            m = par >= 0
            c, p = nodes[m], par[m]
            edges = (T['x_t'][c], T['y_t'][c], T['x_t'][p], T['y_t'][p], T['net_t'][c])
        cx_, cy_, px_, py_, en = edges
        fn, fk = _footprint(cx_, cy_, px_, py_, r_of[en], nx, ny)
        b, nb = _batches(fn, fk, rank, max_batches)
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
    stats_dag = dict(regions=0, shifts=0, shifted=0, batches=0, ripped=0, changes=0)
    if ov0 > 0 and dag:
        ch, cv = (G.dh > G.ch).any(0), (G.dv > G.cv).any(0)
        CPH = torch.cat([torch.zeros(ny, 1, device=dev), ch.float().cumsum(1)], 1)
        CPV = torch.cat([torch.zeros(nx, 1, device=dev), cv.T.float().cumsum(1)], 1)
        of = bad_nets()
        stats_dag['ripped'] = len(of)
        _commit(G, T, sol, _h2d(net_nodes(of), dev), -1)
        acc = []                    # picked trees (device), into T at the end (T unchanged till then)

        def dag_of(nodes):
            gi = _h2d(nodes, dev)
            par = T['parent_t'][gi]
            lp = torch.where(par >= 0, torch.searchsorted(gi, par.clamp(min=0)), -1)
            fl = torch.as_tensor(T['fl'][nodes], device=dev); fh = torch.as_tensor(T['fh'][nodes], device=dev)
            D = Dag(T['x_t'][gi], T['y_t'][gi], fl, fh, lp, CPH if detour else CPH * 0, CPV if detour else CPV * 0,
                    nx, ny, L, ratio, tracks)
            return D, gi

        def dag_edges(D, gi):
            """The DAG's edges (child x, y, parent x, y, net), for the batches."""
            ch = D.e_child
            pa = D.slot_par[D.e_slot]
            return D.X[ch], D.Y[ch], D.X[pa], D.Y[pa], T['net_t'][gi[D.orig[ch]]]

        def picked(D, gi, r):
            """The picked trees into acc; with flt each layer change a node (instantgr_flt.pieces)."""
            pk = torch.nonzero(r['picked']).flatten()
            n = len(pk)
            newid = torch.full((D.N,), -1, dtype=torch.long, device=dev)
            newid[pk] = torch.arange(n, device=dev)
            cols = [T['net_t'][gi[D.orig[pk]]], pk >= len(gi), D.X[pk], D.Y[pk], D.FL[pk], D.FH[pk],
                    torch.where(r['parent'][pk] >= 0, newid[r['parent'][pk].clamp(min=0)], -1),
                    r['slo'][pk], r['shi'][pk], r['l1'][pk], r['l2'][pk], r['lay'][pk], r['typ'][pk], r['mid'][pk]]
            if flt:
                f1, f2, p1, p2 = r['f1'][pk], r['f2'][pk], r['p1'][pk], r['p2'][pk]
                par = cols[6]
                c = torch.nonzero((par >= 0) & ((f1 != cols[9]) | (f2 != cols[10]))).flatten()
                if len(c):
                    from .instantgr_flt import pieces
                    p = par[c]
                    c1, c2, q1, q2, a, b, cc = pieces(cols[2][p], cols[3][p], cols[12][c], cols[13][c], cols[9][c],
                                                      f1[c], cols[10][c], f2[c], cols[11][c], p1[c], p2[c])
                    i1, i2 = torch.nonzero(c1).flatten(), torch.nonzero(c2).flatten()
                    stats_dag['changes'] += len(i1) + len(i2)
                    id1 = torch.full((len(c),), -1, dtype=torch.long, device=dev)
                    id1[i1] = n + torch.arange(len(i1), device=dev)
                    id2 = torch.full((len(c),), -1, dtype=torch.long, device=dev)
                    id2[i2] = n + len(i1) + torch.arange(len(i2), device=dev)
                    up2 = torch.where(c1, id1, p)
                    par = par.clone(); par[c] = torch.where(c2, id2, up2)
                    for k, v in ((9, cc['l1']), (10, cc['l2'])):
                        cols[k] = cols[k].clone(); cols[k][c] = v
                    nq = len(i1) + len(i2)
                    fl_q = torch.full((nq,), L - 1, dtype=cols[4].dtype, device=dev)
                    new = [torch.cat([cols[0][c[i1]], cols[0][c[i2]]]), torch.zeros(nq, dtype=torch.bool, device=dev),
                           torch.cat([q1[0][i1], q2[0][i2]]).to(cols[2].dtype),
                           torch.cat([q1[1][i1], q2[1][i2]]).to(cols[3].dtype),
                           fl_q, torch.zeros(nq, dtype=cols[5].dtype, device=dev),
                           torch.cat([p[i1], up2[i2]])]
                    new += [torch.cat([a[ka][i1], b[ka][i2]]) for ka in ('lo', 'hi', 'l1', 'l2', 'l3', 'typ', 'mid')]
                    cols[6] = par
                    cols = [torch.cat([u, v.to(u.dtype)]) for u, v in zip(cols, new)]
            acc.append(tuple(cols))

        def commit_picked(D, r):
            """The picked links' demand (CPU path; the layer changes' by their pieces)."""
            pk = torch.nonzero(r['picked']).flatten()
            Tq = {'parent_t': r['parent'], 'x_t': D.X, 'y_t': D.Y}
            S = SimpleNamespace(typ=r['typ'], mid=r['mid'], l1=r['l1'], l2=r['l2'], l3=r['lay'])
            if not flt:
                _commit(G, Tq, S, pk, 1)
                return
            chg = (r['parent'][pk] >= 0) & ((r['f1'][pk] != r['l1'][pk]) | (r['f2'][pk] != r['l2'][pk]))
            _commit(G, Tq, S, pk[~chg], 1)
            c = pk[chg]
            if len(c):
                from .instantgr_flt import commit as flt_commit
                p = r['parent'][c]
                flt_commit(G, D.X[p], D.Y[p], D.X[c], D.Y[c], r['typ'][c], r['mid'][c], r['l1'][c], r['f1'][c],
                           r['l2'][c], r['f2'][c], r['lay'][c], r['p1'][c], r['p2'][c])
        # one DAG of all the ripped nets (it depends on their trees and the congestion view only): its edges make
        # the batches (InstantGR 2.0: the segments of the augmented DAGs)
        Dall, gall = dag_of(net_nodes(of))
        stats_dag['regions'], stats_dag['shifts'] = Dall.nR, Dall.nshift
        bd = batches(of, dag_edges(Dall, gall))
        stats_dag['batches'] = len(bd)
        if dev.type == 'cuda' and _TRITON_DP:
            # routed batch by batch on the device (attar.algo.instantgr_triton)
            from .instantgr_triton import DagRun
            bn = np.full(E, -1, np.int64)
            for i, sel in enumerate(bd):
                bn[sel] = i
            R = DagRun(Dall, _h2d(bn, dev)[T['net_t'][gall[Dall.orig]]], len(bd), flt=flt)
            for i in range(len(bd)):
                G.costs()
                R.route(i, G, commit=True)
            picked(Dall, gall, R.result())
        else:
            del Dall
            for sel in bd:
                D, gi = dag_of(net_nodes(sel))
                G.costs()
                r = D.run(G, chunk, flt=flt)
                picked(D, gi, r)
                commit_picked(D, r)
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
    o3, o2, _ = G.overflow()
    alive = st['alive']
    t_la = time.time() - t0
    # routes: legs and via stacks (as cugr's)
    all_idx = torch.nonzero(alive).flatten()
    legs, bends, idx = _legs(T, sol, all_idx, dev)
    pl_net, pl = [], []
    netv = torch.as_tensor(owner, device=dev)[torch.as_tensor(T['net'], device=dev).clamp(min=0)]   # (the nets)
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
    rt, routed = _routes_from_3d(d, br_net, planar, pt, gp, play, p_net, ok, E0, g, lo, vias=vias,
                                 source='attar.algo.instantgr')
    routed |= np.isin(np.arange(E0), owner[nets])
    if dev.type == 'cuda':
        torch.cuda.synchronize(dev)
    stats = {'wirelength_um': rt.wirelength(tile), 'vias': rt.vias(), 'branches': len(e),
             'nets_routed': int(routed.sum()), 'overflow_initial': ov0, 'overflow_2d': o2, 'overflow_3d': o3,
             'iterations': 0, 'la_rounds': 0, 'seconds': time.time() - t0, 'seconds_capacity': t_cap,
             'seconds_tree': t_tree - t_cap, 'seconds_2d': t_2d - t_tree, 'seconds_layers': t_la - t_2d,
             'seconds_rrr': t_dag, 'tile': tile, 'grid': (nx, ny), 'incremental': False,
             'nets_rerouted': int((deg >= 2).sum()), 'trees_flute': n_flute, 'engine': 'instantgr', 'cost': cost,
             'overflow_dag': int(o3), 'subnets': int(len(nets)), 'tree_nodes': int(len(all_idx)),
             'batches_pattern': len(bl), 'batches_dag': stats_dag['batches'], 'nets_ripped': [stats_dag['ripped']],
             'dag_regions': stats_dag['regions'], 'dag_shifts': stats_dag['shifts'],
             'dag_nets_shifted': stats_dag['shifted'], 'flt_changes': stats_dag['changes'],
             'seconds_routes': time.time() - t0 - t_la}
    if verbose:
        print('  instantgr: %d nets (%d subnets), %d / %d batches, overflow 3D %d after the pattern routing, %d after '
              'the DAG routing (%d subnets ripped up, %d regions, %d shifted, %d layer changes), WL %d um, %d vias, '
              '%.2fs (pattern %.2f, DAG %.2f)'
              % (stats['nets_routed'], len(nets), len(bl), stats_dag['batches'], ov0, o3, stats_dag['ripped'],
                 stats_dag['regions'], stats_dag['shifted'], stats_dag['changes'], stats['wirelength_um'],
                 stats['vias'], stats['seconds'], t_2d - t_tree, t_dag))
    return rt, stats

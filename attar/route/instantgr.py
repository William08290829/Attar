"""An InstantGR-style global router: 3D pattern routing with the layer assignment inside a tree DP, on conflict-free
batches of nets (S. Lin, L. Xiao, J. Liu, E. Young, "InstantGR: Scalable GPU Parallelization for Global Routing",
ICCAD 2024), on Attar's gcell grid, capacities, pins and trees, in PyTorch (any device).

1. Pins and topology: as attar.route.router (OpenROAD's pin model and Prim-Dijkstra trees, not InstantGR's FLUTE).
   A net's points in one gcell are one tree node (one via stack); a tree edge that would close a cycle through such a
   node is left out (the net stays connected).
2. Batches: nets ranked by HPWL, largest first; rounds of a priority independent set over each net's footprint (the
   gcells on the bounding-box border of each tree edge: every L of the edge lies there), so the nets of one batch
   share no gcell and each batch is routed against the usage of every batch before it (InstantGR's
   generate_batches_rsmt, as GPU-parallel rounds instead of first fit). At most max_batches: the last takes the rest.
3. Per batch, a DP over the trees, bottom up by depth, every net of the batch at once: per node and via stack [a, b]
   (routing layers) the cheapest cost of its subtree; per tree edge every L (either bend) or straight run, each leg
   on any layer of its direction, a via stack at the bend. A gcell edge on layer l costs 1 + history + pres x (its
   excess with one more wire), a via `via`. Then top down each node's stack and each edge's layers, and the batch's
   usage is added (InstantGR's Lshape_route_cuda, as level-synchronous tensor ops instead of a thread per net).
4. Rip-up and reroute: the nets over an overflowing edge are ripped up and routed again (steps 2-3) with the history
   grown on overflowing edges, for `iterations` rounds. InstantGR routes these with its DAG detour stage: not here.
5. Routes: as attar.route.router (one planar segment per leg, a via stack at every point of a net).
"""
import time

import numpy as np
import torch

INF = float('inf')


def _trees(e, enet, gp, play, p_net, ok, lo, L, nx, ny):
    """The routing trees of the branches e (B, 4) of nets enet: nodes (one per net and gcell, sorted by net), per node
    its parent (-1 at a root) and depth, and the routing layers its pins need in its via stack [rmin, rmax] (range
    indices; a node without pins: rmin L, rmax -1)."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import breadth_first_order
    B = len(e)
    k = np.concatenate([(enet * nx + e[:, 0]) * ny + e[:, 1], (enet * nx + e[:, 2]) * ny + e[:, 3]])
    uk, inv = np.unique(k, return_inverse=True)
    N = len(uk)
    u, v = inv[:B], inv[B:]
    nnet = uk // (nx * ny)
    x = uk // ny % nx; y = uk % ny
    first = np.nonzero(np.r_[True, nnet[1:] != nnet[:-1]])[0]

    def bfs(eu, ev, roots):
        """Parents of one breadth-first search from a super root joined to roots: a spanning tree per net."""
        rows = np.concatenate([eu, np.full(len(roots), N)]); cols = np.concatenate([ev, roots])
        G = coo_matrix((np.ones(len(rows), np.int8), (rows, cols)), shape=(N + 1, N + 1)).tocsr()
        _, pred = breadth_first_order(G, N, directed=False, return_predecessors=True)
        par = pred[:N].astype(np.int64)
        par[par == N] = -1
        return par
    parent = bfs(u, v, first)
    # rooted again at each tree's center (the node left by peeling leaves): the DP takes one step per level
    ch = np.nonzero(parent >= 0)[0]
    parent = bfs(ch, parent[ch], _centers(ch, parent[ch], N))
    # depth by pointer jumping
    depth = (parent >= 0).astype(np.int64); anc = parent.copy()
    while (anc >= 0).any():
        m = anc >= 0
        a0 = np.where(m, anc, 0)
        depth = depth + np.where(m, depth[a0], 0)
        anc = np.where(m, anc[a0], -1)
    # the layers of the pins at each node
    pk = (p_net * nx + gp[:, 0]) * ny + gp[:, 1]
    sel = np.nonzero(ok)[0]
    j = np.minimum(np.searchsorted(uk, pk[sel]), N - 1)
    hit = uk[j] == pk[sel]
    pj = j[hit]; pl = np.clip(play[sel[hit]] - lo, 0, L - 1)
    rmin = np.full(N, L, np.int64); rmax = np.full(N, -1, np.int64)
    np.minimum.at(rmin, pj, pl); np.maximum.at(rmax, pj, pl)
    return dict(net=nnet, x=x, y=y, parent=parent, depth=depth, rmin=rmin, rmax=rmax, first=first)


def _centers(u, v, N):
    """The center of each tree of the forest with edges (u, v) over N nodes: peel leaves until one node is left (of
    two joined by an edge, the lower)."""
    deg = np.bincount(u, minlength=N) + np.bincount(v, minlength=N)
    peeled = np.zeros(N, bool)
    while len(u):
        lu, lv = deg[u] == 1, deg[v] == 1
        both = lu & lv
        go = lu | lv
        leaf = np.where(both, np.maximum(u, v), np.where(lu, u, v))[go]
        other = np.where(both, np.minimum(u, v), np.where(lu, v, u))[go]
        peeled[leaf] = True
        np.subtract.at(deg, leaf, 1); np.subtract.at(deg, other, 1)
        u, v = u[~go], v[~go]
    return np.nonzero(~peeled)[0]


def _footprint(cx, cy, px, py, cnet, dev):
    """Per tree edge (child (cx, cy), parent (px, py), compact net cnet) the gcells on its bounding-box border:
    (net, x, y) of each, duplicates kept."""
    x0, x1 = torch.minimum(cx, px), torch.maximum(cx, px)
    y0, y1 = torch.minimum(cy, py), torch.maximum(cy, py)
    out = []
    for lo_, hi_, fix, horiz in ((x0, x1, y0, True), (x0, x1, y1, True), (y0, y1, x0, False), (y0, y1, x1, False)):
        n = hi_ - lo_ + 1
        rep = torch.repeat_interleave(torch.arange(len(n), device=dev), n)
        step = torch.arange(len(rep), device=dev) - torch.repeat_interleave(torch.cumsum(n, 0) - n, n)
        t = lo_[rep] + step
        out.append((cnet[rep], t, fix[rep]) if horiz else (cnet[rep], fix[rep], t))
    return tuple(torch.cat([o[i] for o in out]) for i in range(3))


def _batches(fp_net, fp_cell, rank, alive, ncell, max_batches):
    """Batches of the nets alive (a mask over compact nets): rounds of a priority independent set (a net joins the
    round when it has the best rank in every gcell of its footprint among the nets left), at most max_batches rounds
    (the last takes every net left). Returns per net its batch (-1: not alive) and the number of batches."""
    dev = rank.device
    n = len(rank)
    batch = torch.full((n,), -1, dtype=torch.long, device=dev)
    keep = alive[fp_net]
    en, ec = fp_net[keep], fp_cell[keep]
    left = alive.clone()
    big = torch.iinfo(torch.long).max
    nb = 0
    while len(en):
        if nb == max_batches - 1:
            batch[left] = nb
            nb += 1
            break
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


class _Costs:
    """Per routing layer (range index) the prefix sums of its gcell edge costs, flat: a horizontal layer [ny][nx]
    (rows), a vertical one [nx][ny] (columns). seg(line, a, b, mask): per item and layer the cost of the run on that
    line from gcell a to b (a <= b), inf on the layers outside mask."""

    def __init__(self, LA, layers, hist, pres, dev):
        flat, off, lw, nl = [], [], [], []
        o = 0
        for l in layers:
            c = LA.caps[l]
            cost = 1 + hist[l] + pres * (LA.use[l] + 1 - c).clamp(min=0)
            p = torch.cat([torch.zeros(c.shape[0], 1, device=dev), cost.cumsum(1)], 1)
            flat.append(p.view(-1)); off.append(o); lw.append(p.shape[1]); nl.append(p.shape[0])
            o += p.numel()
        self.flat = torch.cat(flat)
        self.off = torch.tensor(off, device=dev)
        self.lw = torch.tensor(lw, device=dev)
        self.nl = torch.tensor(nl, device=dev)

    def seg(self, line, a, b, mask):
        ln = torch.minimum(line[:, None], self.nl - 1)
        base = self.off + ln * self.lw
        top = self.lw - 1
        c = self.flat[base + torch.minimum(b[:, None], top)] - self.flat[base + torch.minimum(a[:, None], top)]
        return torch.where(mask if mask.dim() == 2 else mask[None], c, INF)


class _DP:
    """The tree DP's state over every node: D (N, L * L) the cost of each subtree per via stack [a, b] (code a * L + b),
    the choices kept for the way down, and the layers chosen."""

    def __init__(self, T, horiz_k, via, dev):
        self.dev = dev
        L = len(horiz_k)
        self.L = L
        self.x = torch.as_tensor(T['x'], device=dev); self.y = torch.as_tensor(T['y'], device=dev)
        par = torch.as_tensor(T['parent'], device=dev)
        self.par = par
        pp = par.clamp(min=0)
        self.px = torch.where(par >= 0, self.x[pp], self.x); self.py = torch.where(par >= 0, self.y[pp], self.y)
        self.Hm = torch.as_tensor(horiz_k, device=dev); self.Vm = ~self.Hm
        k = torch.arange(L, device=dev)
        a, b = k[:, None], k[None, :]
        self.viaM = via * (a - b).abs().float()                       # [curl][parl] vias at a bend
        code_a, code_b = a.expand(L, L).reshape(-1), b.expand(L, L).reshape(-1)
        self.Mc = (code_a[None] <= k[:, None]) & (k[:, None] <= code_b[None])       # [l][code]: stack holds l
        self.McT = self.Mc.T.contiguous()                                            # [code][l]
        rmin = torch.as_tensor(T['rmin'], device=dev); rmax = torch.as_tensor(T['rmax'], device=dev)
        okr = (code_a[None] <= code_b[None]) & (code_a[None] <= rmin[:, None]) & (code_b[None] >= rmax[:, None])
        self.D0 = torch.where(okr, via * (code_b - code_a).float()[None], INF)     # a node's own via stack
        N = len(self.x)
        self.xy = torch.stack([self.x, self.y, self.px, self.py], 1)
        self.D = self.D0.clone()
        self.bestl = torch.zeros(N, L * L, dtype=torch.long, device=dev)
        self.curl = torch.zeros(N, L, dtype=torch.long, device=dev)
        self.cfrom = torch.zeros(N, L, dtype=torch.long, device=dev)
        self.rng = torch.zeros(N, dtype=torch.long, device=dev)
        self.lp = torch.zeros(N, dtype=torch.long, device=dev)       # the layer of the edge at its parent end
        self.lc = torch.zeros(N, dtype=torch.long, device=dev)       # ... and at its child end

    def up(self, idx, C):
        """The nodes idx (none an ancestor of another; their children done): add the cost of their subtree and edge,
        per via stack of their parent, to their parents' D."""
        L = self.L
        n = len(idx)
        cur, cfrom = torch.where(self.Mc[None], self.D[idx][:, None, :], INF).min(2)       # [n][l]
        xy = self.xy[idx]
        x, y, px, py = xy.unbind(1)
        x0, y0 = torch.minimum(xy[:, :2], xy[:, 2:]).unbind(1)
        x1, y1 = torch.maximum(xy[:, :2], xy[:, 2:]).unbind(1)
        S = C.seg(torch.cat([y, py, x, px]), torch.cat([x0, x0, y0, y0]), torch.cat([x1, x1, y1, y1]),
                  torch.cat([self.Hm[None].expand(2 * n, L), self.Vm[None].expand(2 * n, L)]))
        Hy, Hpy, Vx, Vpx = S.view(4, n, L).unbind(0)
        # an L: horizontal at the child's row then vertical at the parent's column, or vertical then horizontal
        TA = cur[:, :, None] + Hy[:, :, None] + self.viaM[None] + Vpx[:, None, :]
        TB = cur[:, :, None] + Vx[:, :, None] + self.viaM[None] + Hpy[:, None, :]
        arr, cl = torch.minimum(TA, TB).min(1)                                              # [n][parl]
        sh, sv = (y == py)[:, None], (x == px)[:, None]
        arr = torch.where(sh, cur + Hy, torch.where(sv, cur + Vx, arr))
        cl = torch.where(sh | sv, torch.arange(L, device=self.dev)[None], cl)
        pm, bl = torch.where(self.McT[None], arr[:, None, :], INF).min(2)                 # per parent stack
        self.D.index_add_(0, self.par[idx], pm)
        self.bestl[idx] = bl; self.curl[idx] = cl; self.cfrom[idx] = cfrom

    def root(self, idx):
        self.rng[idx] = self.D[idx].argmin(1)

    def down(self, idx):
        """The nodes idx (their parents' stacks chosen): the layers of their edge and their own stack."""
        pr = self.rng[self.par[idx]]
        l = self.bestl[idx].gather(1, pr[:, None]).squeeze(1)
        c = self.curl[idx].gather(1, l[:, None]).squeeze(1)
        self.rng[idx] = self.cfrom[idx].gather(1, c[:, None]).squeeze(1)
        self.lp[idx] = l; self.lc[idx] = c

    def pieces(self, idx, lo0):
        """The legs of the edges of nodes idx: rows (edge, dir, line, a, b) and absolute layers, for the first and
        the second leg (the second only on an L: mask)."""
        x, y, px, py = self.x[idx], self.y[idx], self.px[idx], self.py[idx]
        x0, x1 = torch.minimum(x, px), torch.maximum(x, px)
        y0, y1 = torch.minimum(y, py), torch.maximum(y, py)
        lp, lc = self.lp[idx], self.lc[idx]
        sh, sv = y == py, x == px
        bend = ~(sh | sv)
        first_h = sh | (bend & self.Hm[lc])                     # the first leg (at the child) horizontal
        P1 = torch.stack([idx, (~first_h).long(), torch.where(first_h, y, x), torch.where(first_h, x0, y0),
                          torch.where(first_h, x1, y1)], 1)
        P2 = torch.stack([idx, first_h.long(), torch.where(first_h, px, py), torch.where(first_h, y0, x0),
                          torch.where(first_h, y1, x1)], 1)
        return P1, lc + lo0, P2, lp + lo0, bend


def instantgr_route(d, pos=None, adjustment=None, layers=None, iterations=5, via=2.0, pres=4.0, pres_grow=2.0,
                    pres_max=100.0, hist=1.0, max_batches=256, device=None, verbose=True, previous=None):
    """Route every net of d at pos (default: its placement) the InstantGR way (module doc). Returns (GlobalRoutes,
    stats) as attar.route.global_route. previous: accepted for the same call shape; always a full route."""
    from ..rules import routing as R
    from .router import _assemble, _finish, _grid2d, _Layers, _net_branches, grt_pin_roles, pins_from_ir
    t0 = time.time()
    dev = torch.device(device) if device is not None else d.device
    params = ('instantgr', adjustment, layers, iterations, via, pres, pres_grow, pres_max, hist, max_batches, str(dev))
    g, h3, v3 = R.capacity(d, adjustment=adjustment, layers=layers, pos=pos)
    lo0, hi0 = g['layers']
    lo, hi = lo0 + 1, hi0 + 1
    tile, nx, ny = g['tile'], g['nx'], g['ny']
    horiz = np.asarray(g['horizontal']).astype(bool)
    rng_layers = list(range(lo0, hi0 + 1))
    L = len(rng_layers)
    horiz_k = horiz[lo0:hi0 + 1]
    if horiz_k.all() or not horiz_k.any():
        raise ValueError('instantgr_route: the routing layers %d-%d run in one direction only' % (lo, hi))
    t_cap = time.time() - t0
    a = d.raw
    pt, gp, play = pins_from_ir(d, g, lo, hi, pos)
    n_ptr = a['n_ptr'].astype(np.int64)
    E = len(n_ptr) - 1
    p_net = np.repeat(np.arange(E), np.diff(n_ptr))
    deg = np.diff(n_ptr)
    ok = deg[p_net] >= 2
    iterm, drv = grt_pin_roles(d)
    e, enet, n_flute = _net_branches(gp, p_net, deg, E, nx, ny, play=play, iterm=iterm, drv=drv, check=True)
    T = _trees(e, enet, gp, play, p_net, ok, lo, L, nx, ny)
    N = len(T['x'])
    t_tree = time.time() - t0

    # compact nets, their HPWL rank and footprints
    first = T['first']
    cnet_np = np.cumsum(np.r_[0, (T['net'][1:] != T['net'][:-1]).astype(np.int64)])
    n_c = len(first)
    hp = (np.maximum.reduceat(T['x'], first) - np.minimum.reduceat(T['x'], first)
          + np.maximum.reduceat(T['y'], first) - np.minimum.reduceat(T['y'], first))
    rank = np.empty(n_c, np.int64); rank[np.argsort(-hp, kind='stable')] = np.arange(n_c)
    DP = _DP(T, horiz_k, via, dev)
    cnet = torch.as_tensor(cnet_np, device=dev)
    rank_t = torch.as_tensor(rank, device=dev)
    child = torch.nonzero(DP.par >= 0).flatten()
    fn, fx, fy = _footprint(DP.x[child], DP.y[child], DP.px[child], DP.py[child], cnet[child], dev)
    fcell = fx * ny + fy
    depth = T['depth']
    maxd = int(depth.max()) + 1 if N else 1

    LA = _Layers(h3, v3, lo0, hi0, horiz, dev, 0.0)
    H = {l: torch.zeros_like(LA.caps[l]) for l in rng_layers}
    PP1 = torch.zeros(N, 5, dtype=torch.long, device=dev); PL1 = torch.zeros(N, dtype=torch.long, device=dev)
    PP2 = torch.zeros(N, 5, dtype=torch.long, device=dev); PL2 = torch.zeros(N, dtype=torch.long, device=dev)
    BEND = torch.zeros(N, dtype=torch.bool, device=dev)
    routed_e = torch.zeros(N, dtype=torch.bool, device=dev)          # edges with usage on the grid

    def legs(sel_e):
        """The legs (rows, layers) of the edges sel_e."""
        b = BEND[sel_e]
        return torch.cat([PP1[sel_e], PP2[sel_e][b]]), torch.cat([PL1[sel_e], PL2[sel_e][b]])

    def route(alive_c, pres_now):
        """Route the compact nets alive_c (a mask; their usage already removed) in batches."""
        batch, nb = _batches(fn, fcell, rank_t, alive_c, nx * ny, max_batches)
        nb_ = batch[cnet].cpu().numpy()
        sel = np.nonzero(nb_ >= 0)[0]
        key = nb_[sel] * maxd + (maxd - 1 - depth[sel])           # per batch, deepest first
        o = np.argsort(key, kind='stable')
        sel, key = sel[o], key[o]
        cuts = np.r_[0, np.nonzero(np.diff(key))[0] + 1, len(key)]
        order = torch.as_tensor(sel, device=dev)
        grp_b = key[cuts[:-1]] // maxd
        grp_d = maxd - 1 - key[cuts[:-1]] % maxd
        DP.D[order] = DP.D0[order]
        gi = 0
        n_groups = len(grp_b)
        while gi < n_groups:
            b = grp_b[gi]
            gj = gi
            while gj < n_groups and grp_b[gj] == b:
                gj += 1
            C = _Costs(LA, rng_layers, H, pres_now, dev)
            groups = [(order[cuts[k]:cuts[k + 1]], grp_d[k]) for k in range(gi, gj)]
            for idx, dd in groups:
                if dd > 0:
                    DP.up(idx, C)
                else:
                    DP.root(idx)
            for idx, dd in reversed(groups):
                if dd > 0:
                    DP.down(idx)
            ch = torch.cat([idx for idx, dd in groups if dd > 0]) if any(dd > 0 for _, dd in groups) else order[:0]
            if len(ch):
                P1, L1, P2, L2, bend = DP.pieces(ch, lo0)
                PP1[ch], PL1[ch], PP2[ch], PL2[ch], BEND[ch] = P1, L1, P2, L2, bend
                q, ql = legs(ch)
                LA.add(q, ql, torch.arange(len(q), device=dev), 1)
                routed_e[ch] = True
            gi = gj
        return nb

    nb = route(torch.ones(n_c, dtype=torch.bool, device=dev), pres)
    ov0 = LA.overflow()
    tot = ov0
    it = 0
    rerouted = 0
    p_now = pres
    for it in range(iterations):
        if tot <= 0:
            break
        for l in rng_layers:
            H[l] += hist * (LA.use[l] > LA.caps[l])
        q, ql = legs(child)
        over_leg = LA.overflowing(q, ql)
        bad_c = torch.zeros(n_c, dtype=torch.bool, device=dev)
        bad_c[cnet[q[over_leg, 0]]] = True
        sel_e = child[bad_c[cnet[child]]]
        q, ql = legs(sel_e)
        LA.add(q, ql, torch.arange(len(q), device=dev), -1)
        p_now = min(pres_max, p_now * pres_grow)
        route(bad_c, p_now)
        rerouted += int(bad_c.sum())
        tot = LA.overflow()
        if verbose:
            print('  igr: rip-up %d: %d nets rerouted, overflow %d' % (it, int(bad_c.sum()), tot))
    t_2d = time.time() - t0

    # routes
    q, ql = legs(child)
    G = _grid2d(h3, v3, lo0, hi0, dev)
    G.usage(q)
    ov2d, _ = G.overflow()
    o = torch.argsort(q[:, 0], stable=True)
    q, ql = q[o], ql[o]
    pid = torch.arange(len(q), device=dev)
    enet_e = T['net']                                                 # the net of each edge (its child node)
    rt, routed = _assemble(d, q, ql, pid, enet_e, pt, gp, play, p_net, ok, E, g, lo)
    t_la = time.time() - t0
    state = {'params': params, 'grid': (nx, ny, tile, lo0, hi0)}
    stats = _finish(rt, routed, state, dev, t0, (t_cap, t_tree, t_2d, t_la), len(child), (ov0, ov2d, tot), it,
                    0, g, False, rerouted, n_flute)
    stats['batches'] = nb
    stats['router'] = 'instantgr'
    if verbose:
        print('  igr: %d nets, %d tree edges, %d batches, WL %d um, %d vias, overflow 2D %d / 3D %d, %.2fs'
              % (stats['nets_routed'], len(child), nb, stats['wirelength_um'], stats['vias'], ov2d, tot,
                 stats['seconds']))
    return rt, stats

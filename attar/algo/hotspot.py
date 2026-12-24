"""Hotspot repair: an exact post-pass on finished global routes (any router's GlobalRoutes): repair(d, routes).

1. Demand: every planar segment of the routes adds one wire to each gcell edge it spans on its layer (as the routers
   count it; vias add none); overflow_3d is, per layer edge, ceil(demand - capacity) summed.
2. Hotspots: the gcells at the ends of overflowing edges, widened by `margin`; the boxes of their connected groups,
   merged while they overlap, cut into tiles of at most `max_side` gcells (the tiling shifted by half a tile every
   other round, so a tile's border does not stay on a hotspot); each box a region, over all layers. The regions are
   disjoint: each is solved on its own, in parallel.
3. A region's nets: those with a wire on one of its full edges (one more wire would overflow), overflowing edges
   first, at most `max_nets`; every other wire in the region stays (the background). Each net's part inside the
   region falls into connected pieces; the pins in the region and the gcell / layer where a wire crosses the region's
   border are a piece's terminals: a piece is re-solved as a tree over its terminals inside the region; everything
   outside stays as it was, so the net stays connected, on the same layers at the border.
4. Candidates per piece: its present route, and the trees of rounds of negotiated rip-up and reroute inside the region
   (PathFinder costs, history and present overflow; a 3D Steiner tree by repeated shortest paths from the tree grown
   so far over the region's layers, scipy.sparse.csgraph's Dijkstra, a via costing via_weight), then column generation:
   trees priced by the duals of the region's LP relaxation (scipy.optimize.linprog), added while their reduced cost is
   negative (cg_rounds).
5. Selection: an integer program (HiGHS, scipy.optimize.milp) picks one candidate per piece: first the least
   overflow on the region's edges (ceil(demand - capacity) is demand - floor(capacity) for integer demand: linear),
   then, with that overflow, the least via_weight x vias + wire (gcells, plus one per straight run as the routes'
   wirelength counts a segment). The present routes are always a candidate, and the answer is never worse than them
   in that order (at a tie, the present routes); a region that would not get better, exact overflow first, then
   via_weight x vias + wire of its changed nets, keeps them: a region never gets worse.
Dependencies: numpy and scipy (>= 1.10: milp's node_limit and mip_rel_gap) only. Regions are solved in worker processes (spawned:
a script calling it needs the `if __name__ == '__main__':` guard).
6. Rounds while the overflow goes down. The repaired nets' routes are rebuilt from their unit wires and vias (straight
   runs split where a via, a pin or a same-layer branch is); every other net keeps its segments as they were.
"""
import re
import time

import numpy as np

from ..facts import MissingFacts

INF = float('inf')


# ---------------------------------------------------------------------------------------------------- the routes
class _Units:
    """The routes as unit wires and vias in gcell / 0-based layer coordinates, sorted by net.
    wires (n, 5): net, dir (0 h: (x, y) - (x + 1, y); 1 v: (x, y) - (x, y + 1)), layer, x, y; vias (m, 4): net, layer
    (l - l + 1), x, y."""

    def __init__(self, wires, vias):
        o = np.argsort(wires[:, 0], kind='stable'); self.w = wires[o]
        o = np.argsort(vias[:, 0], kind='stable'); self.v = vias[o]


def _to_units(routes, g):
    tile = int(g['tile']); X0, Y0 = int(g['die'][0]), int(g['die'][1])
    s, sn = routes.seg, routes.seg_net
    gx0 = (s[:, 0] - X0 - tile // 2) // tile; gy0 = (s[:, 1] - Y0 - tile // 2) // tile
    gx1 = (s[:, 3] - X0 - tile // 2) // tile; gy1 = (s[:, 4] - Y0 - tile // 2) // tile
    l0, l1 = s[:, 2] - 1, s[:, 5] - 1
    via = (gx0 == gx1) & (gy0 == gy1) & (l0 != l1)
    pl = (l0 == l1) & ((gx0 != gx1) | (gy0 != gy1))
    # planar: one unit per gcell edge spanned
    hz = pl & (gy0 == gy1)
    a = np.where(hz, np.minimum(gx0, gx1), np.minimum(gy0, gy1))
    b = np.where(hz, np.maximum(gx0, gx1), np.maximum(gy0, gy1))
    idx = np.nonzero(pl)[0]
    n = (b - a)[idx]
    rep = np.repeat(idx, n)
    k = np.arange(len(rep)) - np.repeat(np.cumsum(n) - n, n)
    h = hz[rep]
    w = np.stack([sn[rep], (~h).astype(np.int64), l0[rep], np.where(h, a[rep] + k, gx0[rep]),
                  np.where(h, gy0[rep], a[rep] + k)], 1)
    idx = np.nonzero(via)[0]
    lo = np.minimum(l0, l1)[idx]; n = np.abs(l1 - l0)[idx]
    rep = np.repeat(np.arange(len(idx)), n)
    k = np.arange(len(rep)) - np.repeat(np.cumsum(n) - n, n)
    v = np.stack([sn[idx][rep], lo[rep] + k, gx0[idx][rep], gy0[idx][rep]], 1)
    return _Units(w.reshape(-1, 5).astype(np.int64), v.reshape(-1, 4).astype(np.int64))


def _demand(U, L, nx, ny):
    dh = np.zeros((L, ny, max(nx - 1, 0)), np.int64); dv = np.zeros((L, max(ny - 1, 0), nx), np.int64)
    w = U.w
    m = w[:, 1] == 0
    np.add.at(dh, (w[m, 2], w[m, 4], w[m, 3]), 1)
    np.add.at(dv, (w[~m, 2], w[~m, 4], w[~m, 3]), 1)
    return dh, dv


def _overflow(dh, dv, ch, cv):
    o3 = float(np.ceil(np.clip(dh - ch, 0, None)).sum() + np.ceil(np.clip(dv - cv, 0, None)).sum())
    o2 = float(np.ceil(np.clip(dh.sum(0) - ch.sum(0), 0, None)).sum()
               + np.ceil(np.clip(dv.sum(0) - cv.sum(0), 0, None)).sum())
    return o3, o2


# ---------------------------------------------------------------------------------------------------- hotspots
def _regions(dh, dv, ch, cv, margin, max_side, shift):
    """Disjoint boxes (x0, y0, x1, y1), inclusive, around the overflowing edges."""
    from scipy import ndimage
    _, ny, _ = dh.shape
    nx = dv.shape[2]
    hot = np.zeros((ny, nx), bool)
    oh = (dh > ch).any(0); ov = (dv > cv).any(0)
    hot[:, :-1] |= oh; hot[:, 1:] |= oh; hot[:-1, :] |= ov; hot[1:, :] |= ov
    if not hot.any():
        return []
    big = ndimage.binary_dilation(hot, np.ones((2 * margin + 1, 2 * margin + 1), bool)) if margin else hot
    lab, _ = ndimage.label(big)
    boxes = [[s[1].start, s[0].start, s[1].stop - 1, s[0].stop - 1] for s in ndimage.find_objects(lab)]
    # merge overlapping boxes
    changed = True
    while changed:
        changed = False
        out = []
        for b in boxes:
            for o in out:
                if b[0] <= o[2] and o[0] <= b[2] and b[1] <= o[3] and o[1] <= b[3]:
                    o[0], o[1], o[2], o[3] = min(o[0], b[0]), min(o[1], b[1]), max(o[2], b[2]), max(o[3], b[3])
                    changed = True
                    break
            else:
                out.append(list(b))
        boxes = out
    # tiles: a fixed grid of max_side (offset by `shift`), cut out of each box; only tiles with a hot gcell
    res = []
    for x0, y0, x1, y1 in boxes:
        def cuts(a, b):
            c = [a]
            k = (a - shift) // max_side + 1
            while k * max_side + shift <= b:
                c.append(k * max_side + shift); k += 1
            c.append(b + 1)
            return [(c[i], c[i + 1] - 1) for i in range(len(c) - 1) if c[i] <= c[i + 1] - 1]
        for ya, yb in cuts(y0, y1):
            for xa, xb in cuts(x0, x1):
                if hot[ya:yb + 1, xa:xb + 1].any():
                    res.append((xa, ya, xb, yb))
    return res


# ---------------------------------------------------------------------------------------------------- the search
class _Graph:
    """A region's 3D grid graph (scipy CSR; planar edges on the layers of their direction, vias between all layers)
    and a Steiner tree over it by repeated multi-source shortest paths from the tree so far (each step joins the
    nearest terminal not yet in it). Edge ids as _edge_nodes."""

    def __init__(self, W, H, L, okh_l, okv_l):
        from scipy.sparse import csr_matrix
        self.W, self.H, self.L = W, H, L
        NH = L * H * (W - 1); NV = L * (H - 1) * W
        self.NH, self.NV = NH, NV
        ids = [np.arange(NH)[np.repeat(np.asarray(okh_l, bool), H * (W - 1))],
               NH + np.arange(NV)[np.repeat(np.asarray(okv_l, bool), (H - 1) * W)],
               NH + NV + np.arange(max(L - 1, 0) * H * W)]
        self.eid = np.concatenate(ids).astype(np.int64)
        a, b = _edge_nodes(self.eid, W, H, L)
        N = L * H * W
        m = len(self.eid)
        # both directions; data: the edge's index + 1, to find each edge's slots in the CSR arrays
        A = csr_matrix((np.concatenate([np.arange(1, m + 1), np.arange(1, m + 1)]).astype(np.float64),
                       (np.concatenate([a, b]), np.concatenate([b, a]))), shape=(N, N))
        A.sort_indices()
        self.A = A
        self.slot = A.data.astype(np.int64) - 1                  # per CSR slot, its edge (index into eid)
        self.N = N
        self.ratio = 1.5                                         # (path cost / planar distance, running: the limit)
        self.bounded = True                                      # (False: every search unbounded, for the tests)

    def tree(self, costh, costv, czb, terms):
        """Edge ids of a tree over terms (node ids), or [-1] when one cannot be reached."""
        from scipy.sparse.csgraph import dijkstra
        NH, NV = self.NH, self.NV
        c = np.concatenate([np.asarray(costh, np.float64).ravel(), np.asarray(costv, np.float64).ravel(),
                            np.asarray(czb, np.float64).ravel()])[self.eid]
        self.A.data = c[self.slot]
        first = int(terms[0])
        terms = np.unique(np.asarray(terms, np.int64))
        if len(terms) < 2:
            return np.zeros(0, np.int64)
        intree = np.zeros(self.N, bool)
        rest = set(terms.tolist())
        tree = [first]; intree[first] = True; rest.discard(first)
        out = []
        W, HW = self.W, self.H * self.W
        while rest:
            r = np.fromiter(rest, np.int64)
            tr = np.asarray(tree)
            # the search stops at a distance limit (raised until a terminal is in reach): the nodes it settles, the
            # order and the predecessors are those of the full search up to it (only farther nodes are left out)
            lb = 0
            if len(tr) * len(r) < 4000000:          # (in blocks of terminals: at most ~256k pairs at a time)
                ty, tx = (tr % HW) // W, tr % W
                ry, rx = (r % HW) // W, r % W
                step = max(1, (1 << 18) // len(tr))
                lb = min(int((np.abs(ty - ry[i:i + step, None]) + np.abs(tx - rx[i:i + step, None])).min())
                         for i in range(0, len(r), step))
            lim = (lb + 2) * self.ratio * 1.15 if self.bounded else np.inf
            while True:
                dist, pred, _ = dijkstra(self.A, directed=True, indices=tr, return_predecessors=True, min_only=True,
                                         limit=lim)
                dr = dist[r]
                if np.isfinite(dr).any() or lim == np.inf:
                    break
                lim = lim * 2 if lim < 1e7 else np.inf
            k = int(np.argmin(dr))
            j = int(r[k])
            if not np.isfinite(dr[k]):
                return np.full(1, -1, np.int64)
            if lb > 0:
                self.ratio = 0.9 * self.ratio + 0.1 * float(dr[k]) / (lb + 2)
            n = j
            while not intree[n]:
                p = int(pred[n])
                u, v = min(n, p), max(n, p)
                dd = v - u
                if dd == HW:
                    out.append(NH + NV + u)
                elif dd == W:
                    l_, r_ = divmod(u, HW); y, x = divmod(r_, W)
                    out.append(NH + (l_ * (self.H - 1) + y) * W + x)
                else:
                    l_, r_ = divmod(u, HW); y, x = divmod(r_, W)
                    out.append((l_ * self.H + y) * (W - 1) + x)
                intree[n] = True; tree.append(n); rest.discard(n)
                n = p
        return np.asarray(out, np.int64)


def _components(nodes_of_edges, terms):
    """Union-find over the edges' end nodes and the terminals: per component (its edge indices, its terminals)."""
    par = {}

    def find(a):
        while par.get(a, a) != a:
            par[a] = par.get(par[a], par[a])
            a = par[a]
        return a
    for a, b in nodes_of_edges:
        ra, rb = find(a), find(b)
        if ra != rb:
            par[ra] = rb
    comp_e, comp_t = {}, {}
    for i, (a, _) in enumerate(nodes_of_edges):
        comp_e.setdefault(find(a), []).append(i)
    for t in terms:
        comp_t.setdefault(find(t), set()).add(t)
    return [(comp_e.get(r, []), sorted(ts)) for r, ts in comp_t.items()]


def _edge_nodes(e, W, H, L):
    """The two nodes of each local edge id."""
    NH = L * H * (W - 1); NV = L * (H - 1) * W
    e = np.asarray(e, np.int64)
    a = np.empty_like(e); b = np.empty_like(e)
    m = e < NH
    l = e[m] // (H * (W - 1)); r = e[m] % (H * (W - 1)); y = r // (W - 1); x = r % (W - 1)
    a[m] = (l * H + y) * W + x; b[m] = a[m] + 1
    m2 = (e >= NH) & (e < NH + NV)
    q = e[m2] - NH
    l = q // ((H - 1) * W); r = q % ((H - 1) * W); y = r // W; x = r % W
    a[m2] = (l * H + y) * W + x; b[m2] = a[m2] + W
    m3 = e >= NH + NV
    a[m3] = e[m3] - NH - NV; b[m3] = a[m3] + H * W
    return a, b


def _cost(route, W, H, L, terms, via_weight):
    """(wires, vias, runs, secondary cost) of a route (local edge ids)."""
    NH = L * H * (W - 1); NV = L * (H - 1) * W
    r = np.asarray(route, np.int64)
    pl = r[r < NH + NV]; vz = r[r >= NH + NV]
    # nodes touched by a via or a terminal end a straight run
    stop = np.concatenate([vz - NH - NV, vz - NH - NV + H * W, np.asarray(list(terms), np.int64).reshape(-1)])
    hz = pl < NH
    rh = pl % (H * (W - 1)); xh = rh % (W - 1)
    q = pl - NH
    rv = q % ((H - 1) * W); yv = rv // W
    nxt = np.where(hz, pl + 1, pl + W)
    ok = np.where(hz, xh + 1 < W - 1, yv + 1 < H - 1)
    bb = np.where(hz, (pl // (H * (W - 1)) * H + rh // (W - 1)) * W + xh + 1,
                  (q // ((H - 1) * W) * H + yv + 1) * W + rv % W)
    cont = int((ok & np.isin(nxt, pl) & ~np.isin(bb, stop)).sum())
    runs = len(pl) - cont
    return len(pl), len(vz), runs, len(pl) + runs + via_weight * len(vz)


def _count_pieces(jobs, limit):
    """The regions' pieces (as _solve_region forms them: per net, the connected parts of its wires there with two
    terminals or more), without solving them; the count stops once it reaches limit (then at least limit)."""
    n = 0
    for job in jobs:
        W, H, L = job['W'], job['H'], job['L']
        for _net, edges, terms in job['nets']:
            if n >= limit:
                return n
            if len(terms) < 2:                       # (no component with two terminals)
                continue
            ue = np.unique(edges)
            a, b = _edge_nodes(ue, W, H, L)
            n += sum(len(ts) >= 2 for _, ts in _components(list(zip(a.tolist(), b.tolist())), terms.tolist()))
    return n


def _solve_region(job):
    """One region: candidates by negotiation, then the integer program. Returns (region id, {net: new local edge ids
    or None (unchanged)}, info)."""
    t0 = time.time()
    W, H, L = job['W'], job['H'], job['L']
    NH = L * H * (W - 1); NV = L * (H - 1) * W
    ch, cv = job['ch'], job['cv']                       # capacities (float)
    dh, dv = job['dh'].astype(np.float64), job['dv'].astype(np.float64)
    okh, okv = job['okh'], job['okv']
    vw = job['via_weight']
    rng = np.random.default_rng(job['seed'])
    G = _Graph(W, H, L, job['okh_l'], job['okv_l'])
    steiner = G.tree
    # the background: the region's demand without the movable nets' wires
    bh, bv = dh.copy(), dv.copy()
    comms = []                                          # (net, terminals, incumbent edge ids)
    for net, edges, terms in job['nets']:
        e_pl = edges[edges < NH + NV]
        np.subtract.at(bh.reshape(-1), e_pl[e_pl < NH], 1)
        np.subtract.at(bv.reshape(-1), e_pl[e_pl >= NH] - NH, 1)
        ue = np.unique(edges)
        a, b = _edge_nodes(ue, W, H, L)
        for ce, ts in _components(list(zip(a.tolist(), b.tolist())), terms.tolist()):
            if len(ts) < 2:
                continue
            comms.append((net, np.asarray(ts, np.int64), np.sort(ue[ce])))
    info = {'pieces': len(comms), 'capped': job['capped']}
    if not comms:
        return job['rid'], {}, info
    C = len(comms)
    cur = [c[2] for c in comms]
    uh, uv = bh.copy(), bv.copy()

    def add(route, s):
        p = route[route < NH + NV]
        np.add.at(uh.reshape(-1), p[p < NH], s)
        np.add.at(uv.reshape(-1), p[p >= NH] - NH, s)
    for r in cur:
        add(r, 1)

    def ov_of(uh_, uv_):
        return float(np.ceil(np.clip(uh_ - ch, 0, None)).sum() + np.ceil(np.clip(uv_ - cv, 0, None)).sum())
    cands = [{r.tobytes(): r} for r in cur]
    hh = np.zeros_like(ch); hv = np.zeros_like(cv)
    pres = job['pres']
    czb = np.full((max(L - 1, 0), H, W), float(vw))
    flh = np.floor(ch); flv = np.floor(cv)
    rt_ = job.get('region_time') if job.get('work_limit') is None else None    # (wall clock: not with work_limit)
    out_of_time = lambda: rt_ is not None and time.time() - t0 > 0.4 * rt_     # noqa: E731 (region_time's share)
    for it in range(job['cand_rounds']):
        if it and out_of_time():
            break                                   # (region_time: the negotiation's share of it)
        if it:
            hh += job['hist'] * (uh > ch); hv += job['hist'] * (uv > cv)
        order = rng.permutation(C)
        oh_ = uh > ch; ov_ = uv > cv
        n_rr = 0
        for ci in order:
            if out_of_time():                       # (within a round too: the first one is bounded as well)
                break
            r = cur[ci]
            p = r[r < NH + NV]
            if it and not (oh_.reshape(-1)[p[p < NH]].any() or ov_.reshape(-1)[p[p >= NH] - NH].any()):
                continue
            n_rr += 1
            add(r, -1)
            jit = 1.0 + 0.05 * rng.random()
            costh = np.where(okh, jit + hh + pres * np.clip(uh + 1 - flh, 0, None), INF)
            costv = np.where(okv, jit + hv + pres * np.clip(uv + 1 - flv, 0, None), INF)
            t = comms[ci][1]
            t = np.roll(t, -int(rng.integers(len(t))))
            nr = steiner(costh, costv, czb, t)
            if len(nr) and nr[0] < 0:
                nr = r
            nr = np.sort(nr)
            cur[ci] = nr
            add(nr, 1)
            cands[ci].setdefault(nr.tobytes(), nr)
        pres *= job['pres_grow']
        if it and n_rr == 0:
            break
        if ov_of(uh, uv) <= 0 and it >= job['min_rounds']:
            break
    tl_, cgl_ = job['time_limit'], None
    if rt_ is not None:                                 # (region_time: what is left, half of it at most for the CG)
        tl_ = min(tl_, max(0.5, rt_ - (time.time() - t0)))
        cgl_ = tl_ / 2
    sel = _select(comms, cands, bh, bv, ch, cv, W, H, L, vw, tl_, info, job['cg_rounds'], rng,
                  job.get('wl_cap'), job.get('work_limit'), cg_limit=cgl_, cg_tol=job['cg_tol'],
                  tree=(okh, okv, steiner))
    out = {}
    if sel is None:
        info['t'] = time.time() - t0
        return job['rid'], out, info
    by_net = {}
    for ci, (net, _, inc) in enumerate(comms):
        by_net.setdefault(net, []).append((ci, inc))
    raw = {net: edges for net, edges, _ in job['nets']}
    for net, lst in by_net.items():
        if all(np.array_equal(sel[ci], inc) for ci, inc in lst):
            # its pieces as they were: still rebuilt when its wires there are more than its pieces' (a wire twice
            # on an edge, a stub), which the program counted once / not at all
            inc_all = np.concatenate([inc for _, inc in lst])
            if len(raw[net]) == len(inc_all):
                continue
        out[net] = [sel[ci] for ci, _ in lst]
    # the region before and after, exact, in the program's order: overflow (the changed nets' wires once per edge,
    # the others' as they were), then the changed nets' cost (via_weight x vias + wire, their wires as they were
    # before, once per edge after); a region that would not get better (the program's limits) keeps its routes
    ah, av = dh.copy(), dv.copy()
    c_before = c_after = 0.0
    for net, edges, terms in job['nets']:
        if net not in out:
            continue
        e_pl = edges[edges < NH + NV]
        np.subtract.at(ah.reshape(-1), e_pl[e_pl < NH], 1)
        np.subtract.at(av.reshape(-1), e_pl[e_pl >= NH] - NH, 1)
        u = np.unique(np.concatenate(out[net]))
        c_before += _cost(edges, W, H, L, terms.tolist(), vw)[3]
        c_after += _cost(u, W, H, L, terms.tolist(), vw)[3]
        u = u[u < NH + NV]
        np.add.at(ah.reshape(-1), u[u < NH], 1)
        np.add.at(av.reshape(-1), u[u >= NH] - NH, 1)
    if out and (ov_of(ah, av), c_after) >= (ov_of(dh, dv), c_before):
        out = {}
    info['t'] = time.time() - t0
    return job['rid'], out, info


def _model(cols, ccost, cpiece, C, bg, cap, NHV, stage, bound, M):
    """The program over the columns: x (one per column, binary in a MIP), o (one per edge that can overflow, >= 0);
    rows: one per piece (sum x = 1), one per such edge (sum x - o <= floor(capacity) - background); objective:
    stage 1 sum o, stage 2 the columns' costs with sum o <= bound, stage 0 (the LP of the pricing) M sum o + costs.
    Returns (objective, matrix (csr), row lower, row upper, the edges, per edge row its rhs, (er, ec): the edge rows'
    entries)."""
    from scipy.sparse import coo_matrix
    K = len(cols)
    er = np.concatenate([r[r < NHV] for r in cols]) if K else np.zeros(0, np.int64)
    ec = np.repeat(np.arange(K), [int((r < NHV).sum()) for r in cols])
    pe = np.unique(er * C + cpiece[ec])
    maxuse = np.bincount(pe // C, minlength=len(cap))
    risky = np.nonzero(bg + maxuse > cap)[0]
    rid = np.full(len(cap), -1, np.int64); rid[risky] = np.arange(len(risky))
    m = rid[er] >= 0
    er, ec = rid[er[m]], ec[m]
    R = len(risky)
    rhs = cap[risky] - bg[risky]
    nc = K + R
    if stage == 1:
        cost = np.concatenate([np.zeros(K), np.ones(R)])
    elif stage == 2:
        cost = np.concatenate([ccost, np.zeros(R)])
    else:
        cost = np.concatenate([ccost, np.full(R, float(M))])
    rows_i = [cpiece, C + er, C + np.arange(R)]
    cols_i = [np.arange(K), ec, K + np.arange(R)]
    vals = [np.ones(K), np.ones(len(er)), -np.ones(R)]
    rl = [np.ones(C), np.full(R, -np.inf)]
    ru = [np.ones(C), rhs.astype(np.float64)]
    nr = C + R
    if stage == 2:
        rows_i.append(np.full(R, nr)); cols_i.append(K + np.arange(R)); vals.append(np.ones(R))
        rl.append(np.array([-np.inf])); ru.append(np.array([bound + 1e-6]))
        nr += 1
    A = coo_matrix((np.concatenate(vals), (np.concatenate(rows_i), np.concatenate(cols_i))), shape=(nr, nc)).tocsr()
    return cost, A, np.concatenate(rl), np.concatenate(ru), risky, rhs, er, ec


def _lp(cost, A, ru, C, R, time_limit, det=False):
    """The LP relaxation (scipy's HiGHS); None when it has no optimal solution."""
    from scipy.optimize import linprog
    K = A.shape[1] - R
    try:
        res = linprog(cost, A_ub=A[C:], b_ub=ru[C:], A_eq=A[:C], b_eq=np.ones(C),
                      bounds=[(0, 1)] * K + [(0, None)] * R, method='highs',
                      options={} if det else {'time_limit': float(max(time_limit, 0.5))})
    except ValueError:
        return None
    return res if res.status == 0 else None


def _price(comms, cands, cols_of, bg, cap, W, H, L, vw, M, rounds, time_limit, info, rng, tree, det=False,
           tol=0.0, hard=False):
    """Column generation: the LP over the candidates; per piece a tree on the edge prices (its dual) added while its
    reduced cost is negative (tree: the region's (okh, okv, Steiner tree function)). Returns the LP bound on the
    region's overflow (sum o at the last LP). hard (region_time): time_limit bounds the whole of it (each LP gets what
    is left, the pricing stops when it is spent), not each LP."""
    NH = L * H * (W - 1); NV = L * (H - 1) * W
    okh, okv, steiner = tree
    czb = np.full((max(L - 1, 0), H, W), float(vw))
    C = len(comms)
    lpb = lpo = None
    t0 = time.time()
    info['cg_rounds'] = 0
    for _ in range(rounds):
        info['cg_rounds'] += 1
        cols, ccost, cpiece = cols_of()
        cost, A, rl, ru, risky, rhs, er, ec = _model(cols, ccost, cpiece, C, bg, cap, NH + NV, 0, None, M)
        left = time_limit - (time.time() - t0) if hard else time_limit
        if hard and left <= 0:
            break
        res = _lp(cost, A, ru, C, len(cost) - len(cols), left, det)
        if res is None:
            break
        K = len(cols)
        lpb = float(res.x[K:].sum())
        if tol and lpo is not None and lpo - res.fun < tol * abs(lpo):
            break                                   # (the last columns improved the LP objective by less than tol)
        lpo = float(res.fun)
        mu = res.eqlin.marginals
        pi = np.zeros(NH + NV)
        pi[risky] = np.clip(-res.ineqlin.marginals, 0, None)
        costh = np.where(okh, 1.0 + pi[:NH].reshape(L, H, W - 1), INF)
        costv = np.where(okv, 1.0 + pi[NH:].reshape(L, H - 1, W), INF)
        added = 0
        for ci in range(C):
            if hard and time.time() - t0 > time_limit:
                break
            t = comms[ci][1]
            t = np.roll(t, -int(rng.integers(len(t))))
            nr = steiner(costh, costv, czb, t)
            if len(nr) and nr[0] < 0:
                continue
            nr = np.sort(nr)
            k = nr.tobytes()
            if k in cands[ci]:
                continue
            p = nr[nr < NH + NV]
            red = _cost(nr, W, H, L, t.tolist(), vw)[3] + pi[p].sum() - mu[ci]
            if red < -1e-6:
                cands[ci][k] = nr; added += 1
        if not added or (not det and time.time() - t0 > time_limit):
            break
    return lpb


def _select(comms, cands, bh, bv, ch, cv, W, H, L, vw, time_limit, info, cg_rounds=0, rng=None, wl_cap=None,
            work_limit=None, cg_limit=None, cg_tol=0.0, tree=None):
    """The integer program over the candidates (after column generation when cg_rounds). Returns per piece its
    chosen route (or None: the present ones). wl_cap: a piece's candidates at most that many gcells of wire longer
    than its present route (None: any)."""
    NH = L * H * (W - 1); NV = L * (H - 1) * W
    C = len(comms)
    cap = np.concatenate([np.floor(ch).reshape(-1), np.floor(cv).reshape(-1)])
    bg = np.concatenate([bh.reshape(-1), bv.reshape(-1)])
    cache = {}

    def cols_of():
        cols, ccost, cpiece = [], [], []
        for ci in range(C):
            lim = None
            for k, r in cands[ci].items():
                if (ci, k) not in cache:
                    cache[(ci, k)] = _cost(r, W, H, L, comms[ci][1].tolist(), vw)
                c4 = cache[(ci, k)]
                if wl_cap is not None:                  # (the first candidate: the present route)
                    if lim is None:
                        lim = c4[0] + wl_cap
                    elif c4[0] > lim:
                        continue
                cols.append(r); cpiece.append(ci); ccost.append(c4[3])
        return cols, np.asarray(ccost, np.float64), np.asarray(cpiece, np.int64)
    M = 1000.0
    t0 = time.time()
    if cg_rounds:
        info['lp_bound'] = _price(comms, cands, cols_of, bg, cap, W, H, L, vw, M, cg_rounds,
                                  time_limit if cg_limit is None else cg_limit, info, rng, tree, work_limit is not None,
                                  cg_tol if work_limit is not None else 0.0, hard=cg_limit is not None)
    cols, ccost, cpiece = cols_of()
    K = len(cols)
    # the present routes: each piece's first candidate
    first = np.zeros(C, np.int64); seen = np.zeros(C, bool)
    for k in range(K):
        if not seen[cpiece[k]]:
            first[cpiece[k]] = k; seen[cpiece[k]] = True
    if (np.bincount(cpiece, minlength=C) <= 1).all():
        return None
    x0 = np.zeros(K); x0[first] = 1
    tl = max(0.5, time_limit - (time.time() - t0))

    def solve(stage, bound, start):
        from scipy.optimize import Bounds, LinearConstraint, milp
        cost, A, rl, ru, risky, rhs, er, ec = _model(cols, ccost, cpiece, C, bg, cap, NH + NV, stage, bound, M)
        R = len(risky)
        o_s = np.clip(np.bincount(er, weights=start[ec], minlength=R) - rhs, 0, None)
        res = milp(cost, integrality=np.concatenate([np.ones(K), np.zeros(R)]),
                   bounds=Bounds(np.zeros(K + R), np.concatenate([np.ones(K), np.full(R, np.inf)])),
                   constraints=LinearConstraint(A, rl, ru),
                   options={'node_limit': int(work_limit), 'mip_rel_gap': 0.0, 'disp': False} if work_limit is not None
                   else {'time_limit': float(max(tl / 2, 0.5)), 'mip_rel_gap': 0.0, 'disp': False})
        if res.x is None:
            return None, o_s.sum(), o_s.sum()
        x = (res.x[:K] > 0.5).astype(np.float64)
        o = np.clip(np.bincount(er, weights=x[ec], minlength=R) - rhs, 0, None)
        if np.bincount(cpiece, weights=x, minlength=C).min() < 1 or o.sum() > o_s.sum() or \
                (stage == 2 and (o.sum(), x @ ccost) > (o_s.sum(), start @ ccost)):
            x, o = start, o_s                       # (a time limit's worse answer, overflow then cost: the start)
        return x, o.sum(), o_s.sum()
    x1, ov1, ov0 = solve(1, None, x0)
    if x1 is None:                                   # (no solution within the time limit: the start)
        x1 = x0                                      # (ov1: the start's)
    # the answers in the program's order, overflow then cost; at a tie the earlier one (the present routes first):
    # stage 1 only bounds the overflow, so at the present routes' overflow its answer can cost more than they do
    best = min([(ov0, x0 @ ccost, 0, x0), (ov1, x1 @ ccost, 1, x1)], key=lambda t: t[:3])
    x2, ov2, _ = solve(2, ov1, best[3])
    if x2 is not None:
        best = min([best, (ov2, x2 @ ccost, 2, x2)], key=lambda t: t[:3])
    x = best[3]
    out = [None] * C
    for k in np.nonzero(x > 0.5)[0]:
        out[cpiece[k]] = cols[k]
    for ci in range(C):
        if out[ci] is None:
            out[ci] = cols[first[ci]]
    return out


# ---------------------------------------------------------------------------------------------------- assembly
def _segments(w, v, pins, tile, X0, Y0):
    """One net's segments (dbu, levels) from its unit wires w (n, 4: dir, layer, x, y) and vias v (m, 3: layer, x, y):
    straight runs of a layer split where a via ends, a pin (layer, x, y) is or a wire branches off on the same layer
    (a node with 3 or more unit wires: a layer carrying both directions, as a route read from another router may;
    the region solver's own pieces keep each layer's one direction); unit vias."""
    w = np.unique(w, axis=0) if len(w) else w.reshape(0, 4)
    v = np.unique(v, axis=0) if len(v) else v.reshape(0, 3)
    ends = np.concatenate([w[:, 1:], np.stack([w[:, 1], w[:, 2] + (w[:, 0] == 0), w[:, 3] + (w[:, 0] == 1)], 1)])
    nodes, deg = np.unique(ends, axis=0, return_counts=True)
    pins = np.asarray(pins, np.int64).reshape(-1, 3)
    stop = np.concatenate([nodes[deg >= 3], v, v + [1, 0, 0], pins])
    B = int(max(stop.max() if len(stop) else 0, w[:, 1:].max() if len(w) else 0)) + 2
    key = lambda l, x, y: (l * B + x) * B + y  # noqa: E731
    skey = key(stop[:, 0], stop[:, 1], stop[:, 2])
    out = []
    c = lambda q, o: q * tile + tile // 2 + o  # noqa: E731
    for dr in (0, 1):
        q = w[w[:, 0] == dr]
        if not len(q):
            continue
        # sort by (layer, line, position); a run ends at a gap, a new line or layer, or a node in stop
        line = q[:, 3] if dr == 0 else q[:, 2]; pos = q[:, 2] if dr == 0 else q[:, 3]
        o = np.lexsort((pos, line, q[:, 1]))
        q, line, pos = q[o], line[o], pos[o]
        end = np.ones(len(q), bool)
        end[:-1] = (q[1:, 1] != q[:-1, 1]) | (line[1:] != line[:-1]) | (pos[1:] != pos[:-1] + 1)
        nk = key(q[:, 1], pos + 1, line) if dr == 0 else key(q[:, 1], line, pos + 1)
        end |= np.isin(nk, skey)
        ei = np.nonzero(end)[0]
        si = np.concatenate([[0], ei[:-1] + 1])
        l, a, b, ln = q[ei, 1] + 1, c(pos[si], X0 if dr == 0 else Y0), c(pos[ei] + 1, X0 if dr == 0 else Y0), line[ei]
        if dr == 0:
            out.append(np.stack([a, c(ln, Y0), l, b, c(ln, Y0), l], 1))
        else:
            out.append(np.stack([c(ln, X0), a, l, c(ln, X0), b, l], 1))
    out.append(np.stack([c(v[:, 1], X0), c(v[:, 2], Y0), v[:, 0] + 1, c(v[:, 1], X0), c(v[:, 2], Y0), v[:, 0] + 2], 1))
    return np.concatenate([np.asarray(o_, np.int64).reshape(-1, 6) for o_ in out])


# ---------------------------------------------------------------------------------------------------- the pass
def repair(d, routes, pos=None, adjustment=None, layers=None, timing='auto', freeze_w=0.5, timing_steps=(0.05, 0.005),
           timing_tol=1.0, verbose=True, work_limit=50, **kw):
    """Repair the overflow hotspots of routes (GlobalRoutes, from any router, on d's gcell grid and capacities: the
    same adjustment / layers / pos as the routing) exactly, region by region (see the module docstring). Returns
    (GlobalRoutes, stats): the routes as they were (the same object) when they have no overflow or no net
    changed; stats: overflow_3d / overflow_2d before and after, vias, wirelength_um, nets changed, seconds (with the
    timing guard: all its tries and timing runs), and per
    round (rounds) its regions, nets changed, overflow, pieces, LP bound (with column generation), slowest region's
    seconds and most column generation rounds in a region (cg_rounds_max). rounds: hotspot rounds at most (the capped
    rounds of wl_cap='auto' not counted); margin: gcells around the overflowing edges; max_side: a region's largest side; max_nets: re-solved nets per region at most; cand_rounds /
    min_rounds: negotiation rounds generating the candidates (at least min_rounds once overflow-free); via_weight: a
    via's cost in gcells of wire (secondary objective, after overflow); time_limit: seconds per integer program
    (with work_limit=None only);
    grow / grow_steps / min_gain: after two rounds that lowered the overflow by less than min_gain of it, regions
    (margin, side, nets) grow by grow, at most grow_steps times; then it stops; time_budget: seconds after which no
    new round starts (None: no limit; with the timing guard's tries, for all of them together: no try after it is spent); cg_rounds: column generation rounds per region (0: off; 'auto', the default: with work_limit, 10 when the first round with regions re-solves fewer than cg_pieces (an int >= 0; 4000,
    the default) pieces (counted before solving it, and only up to cg_pieces: cheap there, and fewer vias / less
    overflow on small designs), else 0 (on many pieces it takes most of the time; also 0 when no round has regions),
    each region's stopping once a round's new columns lower its LP objective by less than cg_tol (>= 0; 0.02, the
    default; 0: to its end; with work_limit only: passing it with work_limit=None or cg_rounds=0 raises ValueError) of it, the objective being the program's whole weighted one (the
    overflow term at weight 1000 plus vias and wire), not the overflow alone; an int >= 0 sets the rounds;
    10 with work_limit=None; cg_pieces with anything but cg_rounds='auto' and work_limit raises ValueError;
    stats['cg_rounds'] / stats['pieces_first'] tell what was chosen (pieces_first: the count, at least cg_pieces when
    it reached it; None unless cg_rounds='auto' with work_limit counted it; cg_rounds 0 when there was no overflow);
    under the timing guard it is decided once, on the first try, and kept for the others). How the two defaults were
    chosen: both are budgets, like work_limit, set on validation designs; cg_tol=0.02 is the only one of 0, 0.001,
    0.005 and 0.02 that kept nangate45 bp_be_top / bp_multi_top / swerv_wrapper within 1.2x of the wall-clock mode's
    time; cg_pieces=4000 lies in the gap between 2781 and 6802 first-round pieces of the 28 designs in the 1.1.8
    table of docs/validation/global_routing.md, where any value from 2782 to 6802 gives the same routes on all of them;
    cg_rounds=0 / cg_tol=0 turn them off; slack: a region's
    nets are those over an edge with less than slack tracks free (1: full edges), overflowing ones first;
    hist / pres / pres_grow: the negotiation's history and present-overflow costs; workers: processes (default:
    torch.get_num_threads(), each worker using about one core); wl_cap: a re-solved piece at most that many gcells of wire longer than it was (None: no cap;
    'auto', the default: with work_limit, capped (0) from the first round when it re-solves cap_nets (region, net)
    pairs or more, until a capped round lowers the overflow by less than cap_gain of it, then uncapped; else uncapped; with work_limit=None, uncapped except under a time_budget that 20 rounds at the first round's pace would
    exceed: then rounds with wl_cap=0 (much faster on large designs) from the second (from the first when it
    re-solves cap_nets (region, net) pairs or more, judged before solving it), and from the first of them that
    lowers the overflow by less than cap_gain of it, uncapped ones again; the capped rounds are not counted in rounds).
    work_limit: 50 (the default): deterministic, the same routes for the same input under any load (within one CPU
    architecture: x86 and aarch64 can differ): each integer program stops after that many branch-and-bound nodes, the
    LPs run to their end (column generation: cg_rounds / cg_pieces / cg_tol), time_budget raises ValueError, and wl_cap='auto' caps by size only
    (cap_nets); no decision reads the clock. None: the wall-clock mode (opt-in): each region's programs stop at
    time_limit seconds and time_budget ends the rounds, so a loaded or slower machine can give other routes.
    work_budget: 'auto' (the default: 300000 with work_limit, None with work_limit=None) / N: no new round once the
    rounds so far re-solved that many pieces in all (deterministic; None: no limit; it bounds only the largest
    designs: edit_dist_a stops after 12 rounds; with the timing guard's tries, one budget for all of them: a try
    gets what the tries before left, none starts once it is spent); with work_limit, it takes time_budget's place.
    region_time: None (the default: no per-region budget) or seconds per region in all, with work_limit=None only
    (wall clock; with work_limit it raises ValueError): its negotiation stops at 0.4 of it, the rest (at most
    time_limit) is shared by the column generation (half of it at most, its LPs and pricing included) and the two
    integer programs (what the column generation left, half each). A bound on the whole region up to one Steiner tree
    (the checks are between nets) and HiGHS's 0.5 s floor per program;
    rounds then wait less on a single large region (edit_dist_a, region_time=20, work_budget None: overflow 65766 in
    476 s, where 1.1.4's wall-clock mode took 640-665 s to 68024-68191).
    timing: 'auto' (the default) / True: when d has static timing (the 'sta' fact; True without it raises
    MissingFacts, 'auto' repairs timing-blind), the routes are
    timed first (d.timing(pos, routes=routes)) and the nets with a sink of criticality freeze_w or more
    (attar.algo.tdgr.pin_weights: 0.5 at half the WNS) keep their routes (frozen); the repaired routes are timed
    again, and if their WNS is worse by more than timing_tol ps or their TNS by more than timing_tol ps + 1%, the
    repair runs again from the same routes with more nets frozen (freeze_w lowered to each of timing_steps), then
    the routes are returned as they were. None: timing-blind (as on a design without timing). Or an array (E,) of per-net weights (frozen: weight >= freeze_w; no guard).
    stats then also hold timing_frozen_nets, timing_freeze_w and, when timed, wns / tns before and after
    (wns_before, tns_before, wns, tns) and timing_tries (per try: freeze_w, frozen nets, overflow_3d, wns, tns)."""
    from ..eval.rules import routing as R
    _check_cg(kw)
    if 'cg_tol' in kw and work_limit is None:
        raise ValueError('hotspot.repair: cg_tol stops the column generation with work_limit only (with '
                         'work_limit=None the time limits do and cg_tol would be ignored)')
    if 'cg_tol' in kw and kw.get('cg_rounds', 'auto') == 0:
        raise ValueError('hotspot.repair: cg_tol stops the column generation, which cg_rounds=0 turns off (cg_tol '
                         'would be ignored)')
    if 'cg_pieces' in kw and not (kw.get('cg_rounds', 'auto') == 'auto' and work_limit is not None):
        raise ValueError("hotspot.repair: cg_pieces decides cg_rounds='auto' with work_limit only (otherwise "
                         'cg_pieces would be ignored)')
    if kw.get('region_time') is not None and work_limit is not None:
        raise ValueError('hotspot.repair: region_time is a wall-clock budget: it needs work_limit=None (with '
                         'work_limit the programs are node-limited and region_time would be ignored)')
    _check_knobs(dict(kw, work_limit=work_limit))
    t_call = time.time()
    kw['capacity'] = kw.get('capacity') or R.capacity(d, adjustment=adjustment, layers=layers, pos=pos)   # (once)
    kw['work_limit'] = work_limit
    if not isinstance(timing, str) and np.ndim(timing) == 0:
        timing = bool(timing)                        # (timing=1, np.bool_: a flag, not weights)
    if isinstance(timing, str) and timing != 'auto':
        raise ValueError("hotspot.repair: timing is 'auto', True, False / None or per-net weights, not %r" % timing)
    if timing is False:
        return _repair(d, routes, pos, adjustment, layers, verbose=verbose, **kw)
    if not isinstance(timing, (bool, str)):
        nw = np.asarray(timing, np.float64)
        if nw.shape != (routes.E,):
            raise ValueError('hotspot.repair: timing weights must have shape (%d,) (one per net), not %s'
                             % (routes.E, nw.shape))
        rt, st = _repair(d, routes, pos, adjustment, layers, frozen=nw >= freeze_w, verbose=verbose, **kw)
        st.update(timing_frozen_nets=int((nw >= freeze_w).sum()), timing_freeze_w=freeze_w)
        return rt, st
    try:
        d.require('sta')
    except MissingFacts:
        if timing is True:                           # (asked for explicitly: no timing-blind fallback)
            raise
        return _repair(d, routes, pos, adjustment, layers, verbose=verbose, **kw)
    state = _state(routes, kw['capacity'])           # (once: the tries below start from the same routes)
    _, _, ch, cv, dh, dv = state
    if _overflow(dh, dv, ch, cv)[0] <= 0:            # (nothing to repair: not timed)
        return _repair(d, routes, pos, adjustment, layers, verbose=verbose, state=state, **kw)
    from .tdgr import pin_weights
    tm0 = d.timing(pos, routes=routes)
    w0, t0_ = float(tm0.wns), float(tm0.tns)
    pw = pin_weights(tm0)
    nw = np.zeros(routes.E); np.maximum.at(nw, d.p_net.cpu().numpy(), pw)
    tries, timed_other, ok = [], False, False
    pieces_first = None
    tb, t_start = kw.pop('time_budget', None), time.time()
    wb, used = kw.pop('work_budget', 'auto'), 0
    if isinstance(wb, str):                          # ('auto', as _repair reads it)
        wb = 300000 if work_limit is not None else None
    for fw in (freeze_w,) + tuple(timing_steps):
        fz = nw >= fw
        left = None if tb is None else max(tb - (time.time() - t_start), 0.0)     # one budget for all the tries
        wleft = None if wb is None else wb - used                                 # (and one work budget)
        if tries and ((left is not None and left <= 0) or (wleft is not None and wleft <= 0)):
            break                                    # (spent by the tries before: no further try, not even a round)
        rt, st = _repair(d, routes, pos, adjustment, layers, frozen=fz, verbose=verbose, time_budget=left,
                         work_budget=wleft, state=state, **kw)
        used += sum(x['pieces'] for x in st['rounds'])
        if isinstance(kw.get('cg_rounds', 'auto'), str):    # (cg decided once per call: the first try's, kept)
            kw['cg_rounds'], pieces_first = st['cg_rounds'], st['pieces_first']
        else:
            st['pieces_first'] = pieces_first
        if rt is routes:
            wn, tn = w0, t0_
        else:
            tm = d.timing(pos, routes=rt)
            wn, tn = float(tm.wns), float(tm.tns)
            timed_other = True
        tries.append({'freeze_w': fw, 'frozen': int(fz.sum()), 'overflow_3d': st['overflow_3d'], 'wns': wn, 'tns': tn})
        if verbose:
            print('  hotspot: timing, %d nets frozen (weight >= %g): WNS %.1f -> %.1f ps, TNS %.0f -> %.0f ps'
                  % (fz.sum(), fw, w0, wn, t0_, tn))
        ok = wn >= w0 - timing_tol and tn >= t0_ - timing_tol - 0.01 * abs(t0_)
        if ok:
            break
    if not ok:
        rt, wn, tn = routes, w0, t0_                # every try worse in timing (or the budget spent): as they were
        st.update(overflow_3d=st['overflow_3d_before'], overflow_2d=st['overflow_2d_before'], vias=st['vias_before'],
                  wirelength_um=st['wirelength_um_before'], nets_changed=0)
    if rt is routes and timed_other:                 # (the timer keeps the last routes it timed)
        d.timing(pos, routes=routes)
    st.update(timing_frozen_nets=int(fz.sum()) if rt is not routes else 0, timing_freeze_w=fw if rt is not routes else None,
              wns_before=w0, tns_before=t0_, wns=wn, tns=tn, timing_tries=tries,
              seconds=time.time() - t_call)           # (all the tries and the timing runs)
    return rt, st


def _grid(U, g, h3, v3):
    """The layers (L: the routing layers and any the units U use) and per layer the edges' capacities (ch, cv)."""
    nx, ny = int(g['nx']), int(g['ny'])
    L = max(g['layers'][1] + 1, int(U.w[:, 2].max()) + 1 if len(U.w) else 0, int(U.v[:, 1].max()) + 2 if len(U.v) else 0)
    ch = np.zeros((L, ny, nx - 1)); cv = np.zeros((L, ny - 1, nx))
    nL = min(L, len(h3))
    ch[:nL] = h3[:nL]; cv[:nL] = v3[:nL]
    return L, ch, cv


def _check_cg(kw):
    """repair's column generation knobs: cg_rounds 'auto' or an int >= 0, cg_pieces an int >= 0, cg_tol a number
    >= 0 (ValueError otherwise)."""
    def nat(x):
        return isinstance(x, (int, np.integer)) and not isinstance(x, bool) and x >= 0
    cr = kw.get('cg_rounds', 'auto')
    if not (cr == 'auto' if isinstance(cr, str) else nat(cr)):
        raise ValueError("hotspot.repair: cg_rounds is 'auto' or an int >= 0, not %r" % (cr,))
    if 'cg_pieces' in kw and not nat(kw['cg_pieces']):
        raise ValueError('hotspot.repair: cg_pieces is an int >= 0, not %r' % (kw['cg_pieces'],))
    if 'cg_tol' in kw:
        t = kw['cg_tol']
        if isinstance(t, bool) or not isinstance(t, (int, float, np.number)) or not t >= 0:
            raise ValueError('hotspot.repair: cg_tol is a number >= 0, not %r' % (t,))


def _check_knobs(kw):
    """repair's knobs that would otherwise be ignored or read as 'auto': ValueError."""
    for k in ('wl_cap', 'work_budget'):                                       # (cg_rounds: _check_cg)
        if isinstance(kw.get(k), str) and kw[k] != 'auto':
            raise ValueError("hotspot.repair: %s is 'auto' or a number, not %r" % (k, kw[k]))
    if kw.get('time_budget') is not None and kw.get('work_limit', 50) is not None:
        raise ValueError('hotspot.repair: time_budget is a wall-clock budget: it needs work_limit=None (with '
                         'work_limit no decision reads the clock and time_budget would be ignored)')


def check_params(params, who, hotspot=True):
    """A router's hotspot_params: ValueError when given (non-empty) without hotspot=True, or when they set what the
    repair takes from the routing itself (pos, adjustment, layers, capacity)."""
    if params and not hotspot:
        raise ValueError('%s: hotspot_params without hotspot=True would be ignored' % who)
    bad = sorted({'pos', 'adjustment', 'layers', 'capacity'} & set(params or {}))
    if bad:
        raise ValueError('%s: hotspot_params cannot set %s (the repair uses the routing\'s own pos, adjustment, layers '
                         'and capacity)' % (who, ', '.join(bad)))


def _state(routes, capacity):
    """The routes' units and demand on the capacity (R.capacity's result): (U, L, ch, cv, dh, dv). Built once per
    repair() call and shared by its passes (the timing guard's tries start from the same routes)."""
    g, h3, v3 = capacity
    U = _to_units(routes, g)
    L, ch, cv = _grid(U, g, h3, v3)
    dh, dv = _demand(U, L, int(g['nx']), int(g['ny']))
    return U, L, ch, cv, dh, dv


def _pool(workers):
    """The regions' worker processes, started fresh (spawn): a forked worker inherits the caller's thread pools
    (HiGHS', OpenMP's) in whatever state they are in and can hang in them. As with any spawned process, each worker
    imports the caller's main script (not as '__main__'): a script that runs the repair must keep its top-level
    work under `if __name__ == '__main__':` (notebooks, python -c and python -m need nothing). The caller's __main__
    is left as it is. A concurrent.futures executor: a worker that dies (as one does without that guard) raises
    in the caller (_map) instead of being replaced over and over."""
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor
    return ProcessPoolExecutor(workers, mp_context=mp.get_context('spawn'), initializer=_one_thread)


def _map(pool, fn, jobs):
    """fn over jobs in the pool's workers, in jobs' order."""
    from concurrent.futures.process import BrokenProcessPool
    try:
        return list(pool.map(fn, jobs, chunksize=1))
    except BrokenProcessPool as e:
        raise RuntimeError("attar.algo.hotspot: a region worker process died. The workers are spawned and import the "
                           "calling script: keep its top-level code under `if __name__ == '__main__':`") from e


def _one_thread():
    """A region worker's initializer: torch (if the worker imported it) at one thread. A worker's solves keep about one
    core busy: HiGHS (its own pool, half the cores, fixed per machine) and numpy's BLAS / OpenMP pools stay idle in them
    (no BLAS work but 1-D dot products; CPU / wall time 1.04 on des_perf_a), so workers x busy threads stays at the
    pool size without capping those pools."""
    import sys
    if 'torch' in sys.modules:
        sys.modules['torch'].set_num_threads(1)


def after_routing(d, rt, st, params=None, pos=None, adjustment=None, layers=None, verbose=False, capacity=None):
    """A router's hotspot=True: repair on rt when overflow remains (params: repair's parameters; capacity: the
    router's R.capacity result, built when None); the stats st then hold the repaired routes' overflow, vias and
    wirelength, stats['hotspot'] the repair's own and seconds its time added; the router's other fields describe
    the routing before the repair. Routes without overflow are returned as they are."""
    check_params(params, 'hotspot')                  # (the routers check before routing; this covers any caller)
    if st['overflow_3d'] <= 0:
        return rt, st
    t0 = time.time()
    kw = dict({'verbose': verbose}, **(params or {}))     # (verbose: the params' if given, else the router's)
    if capacity is not None:
        kw['capacity'] = capacity
    rt, hs = repair(d, rt, pos=pos, adjustment=adjustment, layers=layers, **kw)
    st.update(overflow_3d=hs['overflow_3d'], overflow_2d=hs['overflow_2d'], vias=hs['vias'],
              wirelength_um=hs['wirelength_um'], hotspot=hs, seconds_hotspot=hs['seconds'],
              seconds=st.get('seconds', 0.0) + time.time() - t0)
    return rt, st


def _repair(d, routes, pos=None, adjustment=None, layers=None, rounds=12, margin=3, max_side=24, max_nets=400,
            grow=1.6, grow_steps=2, min_gain=0.01, time_budget=None,
            cand_rounds=12, min_rounds=3, cg_rounds='auto', slack=1, via_weight=2, time_limit=20.0, hist=1.0, pres=1.0,
            pres_grow=1.5, workers=None, seed=0, verbose=True, frozen=None, wl_cap='auto', cap_gain=0.02, work_limit=50,
            work_budget='auto',
            region_time=None, cap_nets=10000, cg_pieces=4000, cg_tol=0.02, capacity=None, state=None):
    """repair's timing-blind pass (frozen: per net, True keeps its routes; capacity: R.capacity's result, built when
    None; state: _state(routes, capacity) when the caller has it)."""
    from ..eval.route.groutes import GlobalRoutes
    from ..eval.rules import routing as R
    import scipy
    if tuple(int(x) for x in re.findall(r'\d+', scipy.__version__)[:2]) < (1, 10):
        raise ImportError('attar.algo.hotspot needs scipy >= 1.10 (scipy.optimize.milp takes node_limit from '
                          '1.9.3, mip_rel_gap from 1.10), not %s' % scipy.__version__)
    t0 = time.time()
    g, h3, v3 = capacity or R.capacity(d, adjustment=adjustment, layers=layers, pos=pos)
    lo0, hi0 = g['layers']
    tile, nx, ny = int(g['tile']), int(g['nx']), int(g['ny'])
    X0, Y0 = int(g['die'][0]), int(g['die'][1])
    horiz = np.asarray(g['horizontal']).astype(bool)
    U, L, ch, cv, dh, dv = state or _state(routes, (g, h3, v3))
    okl = (np.arange(L) >= lo0) & (np.arange(L) <= hi0)
    okh_l = okl & horiz[:L] if len(horiz) >= L else okl
    okv_l = okl & ~horiz[:L] if len(horiz) >= L else okl
    o3, o2 = _overflow(dh, dv, ch, cv)
    stats = {'overflow_3d_before': o3, 'overflow_2d_before': o2, 'overflow_3d': o3, 'overflow_2d': o2,
             'vias_before': routes.vias(), 'wirelength_um_before': routes.wirelength(tile), 'rounds': [],
             'nets_changed': 0, 'seconds': 0.0}
    # cg_rounds='auto': 10 without work_limit; with it, judged on the pieces of the first round that has regions
    # (below); 0 (with pieces_first None) when no round has any
    cg_auto = isinstance(cg_rounds, str) and work_limit is not None
    if isinstance(cg_rounds, str):
        cg_rounds = 0 if work_limit is not None else 10
    stats.update(cg_rounds=cg_rounds, pieces_first=None)
    if o3 <= 0:                                      # (nothing to repair: no column generation ran)
        stats.update(cg_rounds=0, vias=stats['vias_before'], wirelength_um=stats['wirelength_um_before'],
                     seconds=time.time() - t0)
        return routes, stats
    if verbose:
        print('  hotspot: overflow 3D %d before' % o3)
    E = routes.E
    p_net = np.repeat(np.arange(E), np.diff(d.raw['n_ptr'].astype(np.int64)))
    pg = routes.pin_grid; pl = routes.pin_layer
    pin_ok = (pg[:, 0] >= 0) & (pl >= 1)
    pgx = np.where(pin_ok, (pg[:, 0] - X0 - tile // 2) // tile, -1)
    pgy = np.where(pin_ok, (pg[:, 1] - Y0 - tile // 2) // tile, -1)
    pin_ok &= routes.routed()[p_net]
    changed = np.zeros(E, bool)
    if not workers:                                  # (torch's thread count: the cores the caller lets us use)
        import torch
        workers = max(1, torch.get_num_threads())
    pool = _pool(workers)
    try:
        stage, stall = 0, 0
        # wl_cap='auto': under a time budget that 20 rounds at the first (uncapped) round's pace would exceed, rounds
        # with wl_cap=0 (fast, no piece longer) next, then uncapped ones again once they slow down (the capped rounds
        # not counted in rounds); else uncapped throughout
        if isinstance(work_budget, str):            # 'auto': the deterministic mode's bound; none on the clock
            work_budget = 300000 if work_limit is not None else None
        auto = isinstance(wl_cap, str) and (time_budget is not None or work_limit is not None)
        cap, capped, n_capped = (None, False, 0) if isinstance(wl_cap, str) else (wl_cap, False, 0)
        rd = -1
        while rd + 1 < rounds + n_capped:
            rd += 1
            if time_budget is not None and rd and time.time() - t0 > time_budget:
                break
            if work_budget is not None and sum(x['pieces'] for x in stats['rounds']) >= work_budget:
                break                                # (deterministic: the pieces re-solved so far)
            side = int(round(max_side * grow ** stage)); mg = int(round(margin * grow ** stage))
            shift = (side // 2) if rd % 2 else 0
            boxes = _regions(dh, dv, ch, cv, mg, side, shift)
            if not boxes:
                break
            regmap = np.full((ny, nx), -1, np.int64)
            for i, (x0, y0, x1, y1) in enumerate(boxes):
                regmap[y0:y1 + 1, x0:x1 + 1] = i
            jobs = _jobs(U, boxes, regmap, dh, dv, ch, cv, okh_l, okv_l, L, p_net, pin_ok, pgx, pgy, pl,
                         int(round(max_nets * grow ** stage)),
                         dict(via_weight=via_weight, cand_rounds=cand_rounds, min_rounds=min_rounds, cg_rounds=cg_rounds, slack=slack,
                              time_limit=time_limit, hist=hist, pres=pres, pres_grow=pres_grow, wl_cap=cap,
                              work_limit=work_limit, region_time=region_time, cg_tol=cg_tol),
                         seed + 1000 * rd, frozen)
            if not jobs and not _movable_over(U, dh, dv, ch, cv, frozen):
                break                                # (no net that may move is over an overflowing edge: other
                                                     # tilings or larger regions would find none either)
            if cg_auto and jobs:
                # (column generation runs to its end with work_limit: cheap and better on few pieces (fewer vias),
                # most of the time on many; deterministic: the first round's pieces, counted before solving it, up
                # to cg_pieces)
                cg_auto = False
                n0 = _count_pieces(jobs, cg_pieces)
                cg_rounds = 10 if n0 < cg_pieces else 0
                stats.update(cg_rounds=cg_rounds, pieces_first=n0)
                for j in jobs:
                    j['cg_rounds'] = cg_rounds
            if auto and rd == 0 and sum(len(j['nets']) for j in jobs) >= cap_nets:
                # (a first round this large would take much of the budget uncapped: capped from it on)
                cap, capped, auto = 0, True, False
                for j in jobs:
                    j['wl_cap'] = 0
            t_r = time.time()
            res = sorted(_map(pool, _solve_region, jobs), key=lambda r: r[0])
            # apply: the changed nets' wires / vias inside their regions replaced
            U_new, nch = _apply(U, boxes, regmap, res, L)
            dh2, dv2 = _demand(U_new, L, nx, ny)
            o3n, o2n = _overflow(dh2, dv2, ch, cv)
            info = {'round': rd, 'wl_cap': cap, 'side': side, 'regions': len(boxes), 'nets_changed': nch, 'overflow_3d': o3n,
                    'seconds': round(time.time() - t_r, 2),
                    'pieces': int(sum(r[2].get('pieces', 0) for r in res)),
                    'capped': int(sum(r[2].get('capped', 0) for r in res)),
                    'lp_bound': float(sum(r[2].get('lp_bound') or 0 for r in res)),
                    'region_seconds_max': round(max([r[2].get('t', 0) for r in res] or [0]), 2),
                    'cg_rounds_max': max([r[2].get('cg_rounds', 0) for r in res] or [0])}
            stats['rounds'].append(info)
            if verbose:
                print('  hotspot: round %d (regions of %d gcells), %d regions, %d nets changed, overflow 3D %d -> %d, '
                      '%.1fs' % (rd, side, len(boxes), nch, o3, o3n, info['seconds']))
            if o3n > o3:                             # (cannot happen: each region's program starts at its present)
                break
            for _, out, _ in res:
                for net in out:
                    changed[net] = True
            U, dh, dv = U_new, dh2, dv2
            gain = o3 - o3n
            o3, o2 = o3n, o2n
            if o3 <= 0:
                break
            # two rounds (both tilings) with less than min_gain of the overflow: larger regions, up to grow_steps
            stall = stall + 1 if gain < min_gain * (o3 + gain) else 0
            if capped:
                n_capped += 1
            if capped and gain < cap_gain * (o3 + gain):    # capped rounds slowing down: uncapped from here
                cap, capped, stall, auto = None, False, 0, False
            elif auto and rd == 0 and work_limit is None and 20 * (time.time() - t0) > time_budget:
                cap, capped, stall, auto = 0, True, 0, False
            elif stall >= 2:
                stage, stall = stage + 1, 0
                if stage > grow_steps:
                    break
    finally:
        pool.shutdown(wait=True)
    stats['overflow_3d'], stats['overflow_2d'] = o3, o2
    stats['nets_changed'] = int(changed.sum())
    if not changed.any():
        stats.update(vias=stats['vias_before'], wirelength_um=stats['wirelength_um_before'], seconds=time.time() - t0)
        return routes, stats
    # rebuild the changed nets' segments
    cn = np.nonzero(changed)[0]
    wp = np.searchsorted(U.w[:, 0], np.arange(E + 1)); vp = np.searchsorted(U.v[:, 0], np.arange(E + 1))
    pin_idx = np.nonzero(pin_ok & changed[p_net])[0]
    po = np.argsort(p_net[pin_idx], kind='stable'); pin_idx = pin_idx[po]
    pp = np.searchsorted(p_net[pin_idx], np.arange(E + 1))
    segs, snet = [], []
    for n in cn.tolist():
        ix = pin_idx[pp[n]:pp[n + 1]]
        pins = np.stack([pl[ix] - 1, pgx[ix], pgy[ix]], 1)
        s = _segments(U.w[wp[n]:wp[n + 1], 1:], U.v[vp[n]:vp[n + 1], 1:], pins, tile, X0, Y0)
        segs.append(s); snet.append(np.full(len(s), n, np.int64))
    keep = ~changed[routes.seg_net]
    sn = np.concatenate([routes.seg_net[keep]] + snet)
    sg = np.concatenate([routes.seg[keep]] + segs)
    o = np.argsort(sn, kind='stable')
    rt = GlobalRoutes(d, sn[o], sg[o], pin_pt=routes.pin_pt, pin_grid=routes.pin_grid, pin_layer=routes.pin_layer,
                      min_layer=routes.min_layer, source=routes.source + '+hotspot')
    stats.update(vias=rt.vias(), wirelength_um=rt.wirelength(tile), seconds=time.time() - t0)
    if verbose:
        print('  hotspot: overflow 3D %d -> %d, vias %d -> %d, WL %d -> %d um, %d nets changed, %.1fs'
              % (stats['overflow_3d_before'], o3, stats['vias_before'], stats['vias'], stats['wirelength_um_before'],
                 stats['wirelength_um'], stats['nets_changed'], stats['seconds']))
    return rt, stats


def _movable_over(U, dh, dv, ch, cv, frozen):
    """Whether a net not frozen has a wire on an overflowing edge (anywhere, not only inside a region)."""
    w = U.w
    if frozen is not None:
        w = w[~frozen[w[:, 0]]]
    if not len(w):
        return False
    nx = dh.shape[2] + 1
    ny = dv.shape[1] + 1
    hz = w[:, 1] == 0
    dem = np.where(hz, dh[w[:, 2], w[:, 4], np.minimum(w[:, 3], nx - 2)],
                   dv[w[:, 2], np.minimum(w[:, 4], ny - 2), w[:, 3]])
    cap = np.where(hz, ch[w[:, 2], w[:, 4], np.minimum(w[:, 3], nx - 2)],
                   cv[w[:, 2], np.minimum(w[:, 4], ny - 2), w[:, 3]])
    return bool((dem > cap).any())


def _jobs(U, boxes, regmap, dh, dv, ch, cv, okh_l, okv_l, L, p_net, pin_ok, pgx, pgy, pl, max_nets, par, seed,
          frozen=None):
    """The regions' subproblems (local coordinates)."""
    ny, nx = regmap.shape
    w = U.w
    hz = w[:, 1] == 0
    x2 = np.where(hz, w[:, 3] + 1, w[:, 3]); y2 = np.where(hz, w[:, 4], w[:, 4] + 1)
    r1 = regmap[w[:, 4], w[:, 3]]; r2 = regmap[y2, x2]
    inside = (r1 == r2) & (r1 >= 0)
    # edge state: over (demand > capacity), full (one more wire overflows)
    dem = np.where(hz, dh[w[:, 2], w[:, 4], np.minimum(w[:, 3], nx - 2)],
                   dv[w[:, 2], np.minimum(w[:, 4], ny - 2), w[:, 3]])
    cap = np.where(hz, ch[w[:, 2], w[:, 4], np.minimum(w[:, 3], nx - 2)],
                   cv[w[:, 2], np.minimum(w[:, 4], ny - 2), w[:, 3]])
    over = inside & (dem > cap); full = inside & (dem + par['slack'] > cap)
    jobs = []
    nreg = len(boxes)
    # per region, its movable nets: nets over an overflowing edge first, then on full edges
    pri = {}
    for m_, k in ((over, 0), (full, 1)):
        idx = np.nonzero(m_)[0]
        if frozen is not None:                       # (frozen nets keep their routes: never movable)
            idx = idx[~frozen[w[idx, 0]]]
        key = np.unique(r1[idx] * (p_net.max() + 2 if len(p_net) else 1) + w[idx, 0])
        M = (p_net.max() + 2) if len(p_net) else 1
        for rr, nn in zip((key // M).tolist(), (key % M).tolist()):
            lst = pri.setdefault(rr, ([], []))
            lst[k].append(nn)
    sel = {}
    for rr, (a, b) in pri.items():
        sa = list(dict.fromkeys(a)); seen = set(sa)
        sb = [n for n in b if n not in seen]
        sel[rr] = set((sa + sb)[:max_nets])
    if not sel:
        return jobs
    E1 = int(max(max(s) for s in sel.values() if s)) + 1 if any(sel.values()) else 0
    # per (region, net) flags as a dense lookup over the movable pairs
    mov_net = np.zeros(max(E1, 1), bool)
    for s in sel.values():
        mov_net[list(s)] = True
    wn = w[:, 0]
    cand = (wn < len(mov_net)) & mov_net[np.minimum(wn, len(mov_net) - 1)]
    # wires: inside (re-solved) or crossing (terminals) of a movable (region, net)
    wi = np.nonzero(cand & (inside | (r1 != r2)))[0]
    vv = U.v
    rv = regmap[vv[:, 3], vv[:, 2]]
    vi = np.nonzero((vv[:, 0] < len(mov_net)) & mov_net[np.minimum(vv[:, 0], len(mov_net) - 1)] & (rv >= 0))[0]
    pi = np.nonzero(pin_ok & (p_net < len(mov_net)))[0]
    pi = pi[mov_net[p_net[pi]]]
    rp = regmap[pgy[pi], pgx[pi]]
    pi, rp = pi[rp >= 0], rp[rp >= 0]
    # per movable (region, net): its inside wires, vias and terminals (crossing wires' ends inside, pins), the nets of
    # a region in the order of their first wire / via / pin (packed keys region * MK + net)
    MK = int(max(E1, int(wn.max()) + 1 if len(wn) else 0, int(vv[:, 0].max()) + 1 if len(vv) else 0)) + 1
    pk = np.unique(np.asarray([rr * MK + n for rr, s_ in sel.items() for n in s_], np.int64))
    a_, b_, n_ = r1[wi], r2[wi], wn[wi]
    ka, kb = a_ * MK + n_, b_ * MK + n_
    ina, inb = (a_ >= 0) & np.isin(ka, pk), (b_ >= 0) & np.isin(kb, pk)
    m_in = (a_ == b_) & ina
    m_ta, m_tb = (a_ != b_) & ina, (a_ != b_) & inb
    kv = rv[vi] * MK + vv[vi, 0]
    m_v = np.isin(kv, pk)
    kp = rp * MK + p_net[pi]
    m_p = np.isin(kp, pk)
    j = np.arange(len(wi)); nW = len(wi); nV = len(vi)
    t_key = np.concatenate([ka[m_ta], kb[m_tb], kp[m_p]])
    t_val = np.concatenate([w[wi[m_ta]][:, 2:5], np.stack([w[wi[m_tb], 2], x2[wi[m_tb]], y2[wi[m_tb]]], 1),
                            np.stack([pl[pi[m_p]] - 1, pgx[pi[m_p]], pgy[pi[m_p]]], 1)]).astype(np.int64)
    ev_key = np.concatenate([ka[m_in], t_key[:m_ta.sum() + m_tb.sum()], kv[m_v], kp[m_p]])
    ev_rank = np.concatenate([j[m_in], j[m_ta], j[m_tb], nW + np.nonzero(m_v)[0], nW + nV + np.nonzero(m_p)[0]])
    o_ = np.lexsort((ev_rank, ev_key))
    ks, rs = ev_key[o_], ev_rank[o_]
    st_ = np.ones(len(ks), bool); st_[1:] = ks[1:] != ks[:-1]
    keys_f, ranks_f = ks[st_], rs[st_]
    def groups(k, val):
        o2 = np.argsort(k, kind='stable'); k = k[o2]; val = val[o2]
        u, i0 = np.unique(k, return_index=True)
        return dict(zip(u.tolist(), np.split(val, i0[1:])))
    g_e = groups(ka[m_in], wi[m_in])
    g_v = groups(kv[m_v], vi[m_v])
    g_t = groups(t_key, t_val)
    per = {rr: {} for rr in sel}
    for k in keys_f[np.argsort(ranks_f, kind='stable')].tolist():
        per[k // MK][k % MK] = (g_e.get(k, ()), g_v.get(k, ()), g_t.get(k, np.zeros((0, 3), np.int64)))
    for rr in range(nreg):
        if rr not in sel:
            continue
        x0, y0, x1, y1 = boxes[rr]
        W, H = x1 - x0 + 1, y1 - y0 + 1
        if W < 1 or H < 1:
            continue
        NH = L * H * (W - 1); NV = L * (H - 1) * W
        nets = []
        for n, (ei, vi_, ts) in per[rr].items():
            if not len(ei):
                continue
            ei = np.asarray(ei, np.int64)
            q = w[ei]
            lx, ly = q[:, 3] - x0, q[:, 4] - y0
            eid = np.where(q[:, 1] == 0, (q[:, 2] * H + ly) * (W - 1) + lx, NH + (q[:, 2] * (H - 1) + ly) * W + lx)
            if len(vi_):
                qv = vv[np.asarray(vi_, np.int64)]
                eid = np.concatenate([eid, NH + NV + (qv[:, 1] * H + qv[:, 3] - y0) * W + qv[:, 2] - x0])
            tl = np.unique(np.asarray(ts, np.int64).reshape(-1, 3), axis=0)
            tid = (tl[:, 0] * H + tl[:, 2] - y0) * W + tl[:, 1] - x0
            nets.append((n, eid.astype(np.int64), tid.astype(np.int64)))
        if not nets:
            continue
        job = dict(par, rid=rr, W=W, H=H, L=L, nets=nets, seed=seed + rr,
                   ch=ch[:, y0:y1 + 1, x0:x1], cv=cv[:, y0:y1, x0:x1 + 1],
                   dh=dh[:, y0:y1 + 1, x0:x1], dv=dv[:, y0:y1, x0:x1 + 1],
                   okh=np.broadcast_to(okh_l[:, None, None], (L, H, W - 1)),
                   okv=np.broadcast_to(okv_l[:, None, None], (L, H - 1, W)), okh_l=okh_l, okv_l=okv_l)
        job['capped'] = len(set(pri[rr][0]) | set(pri[rr][1])) > max_nets
        jobs.append(job)
    jobs.sort(key=lambda j: -sum(len(e) for _, e, _ in j['nets']))     # (the largest first: less waiting at the end)
    return jobs


def _apply(U, boxes, regmap, res, L):
    """U with the changed nets' units inside their regions replaced by the chosen routes. Returns (U, nets changed)."""
    w, v = U.w, U.v
    add_w, add_v = [], []
    nch = 0
    hz = w[:, 1] == 0
    x2 = np.where(hz, w[:, 3] + 1, w[:, 3]); y2 = np.where(hz, w[:, 4], w[:, 4] + 1)
    r1 = regmap[w[:, 4], w[:, 3]]; r2 = regmap[y2, x2]
    rv = regmap[v[:, 3], v[:, 2]]
    keys_w = {}
    for rid, out, _ in res:
        for net in out:
            keys_w.setdefault(rid, set()).add(net)
    if not keys_w:
        return U, 0
    M = int(max(w[:, 0].max() if len(w) else 0, v[:, 0].max() if len(v) else 0)) + 1
    pairs = np.asarray([r * M + n for r, s in keys_w.items() for n in s], np.int64)
    inside = (r1 == r2) & (r1 >= 0)
    drop_w = inside & np.isin(r1 * M + w[:, 0], pairs)
    drop_v = (rv >= 0) & np.isin(rv * M + v[:, 0], pairs)
    for rid, out, _ in res:
        x0, y0, x1, y1 = boxes[rid]
        W, H = x1 - x0 + 1, y1 - y0 + 1
        NH = L * H * (W - 1); NV = L * (H - 1) * W
        for net, routes_ in out.items():
            nch += 1
            e = np.unique(np.concatenate(routes_))
            h = e[e < NH]; vv = e[(e >= NH) & (e < NH + NV)] - NH; z = e[e >= NH + NV] - NH - NV
            l = h // (H * (W - 1)); r = h % (H * (W - 1))
            add_w.append(np.stack([np.full(len(h), net), np.zeros(len(h), np.int64), l, r % (W - 1) + x0,
                                   r // (W - 1) + y0], 1))
            l = vv // ((H - 1) * W); r = vv % ((H - 1) * W)
            add_w.append(np.stack([np.full(len(vv), net), np.ones(len(vv), np.int64), l, r % W + x0, r // W + y0], 1))
            l = z // (H * W); r = z % (H * W)
            add_v.append(np.stack([np.full(len(z), net), l, r % W + x0, r // W + y0], 1))
    w2 = np.concatenate([w[~drop_w]] + [a.reshape(-1, 5) for a in add_w]).astype(np.int64)
    v2 = np.concatenate([v[~drop_v]] + [a.reshape(-1, 4) for a in add_v]).astype(np.int64)
    return _Units(w2, v2), nch

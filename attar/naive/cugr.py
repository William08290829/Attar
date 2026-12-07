"""cugr: a CUGR-style 3D global routing engine in PyTorch (any device): d.global_route(engine='cugr').

After CUGR (J. Liu, C.-W. Pui, F. Wang, E. F. Y. Young, "CUGR: Detailed-routability-driven 3D global routing with
probabilistic resource model", DAC 2020) and CUGR 2.0 (J. Liu, E. F. Y. Young, "EDGE: Efficient DAG-based global
routing engine", DAC 2023), batched across nets as InstantGR (S. Lin, L. Xiao, J. Liu, E. F. Y. Young, "InstantGR:
Scalable GPU parallelization for global routing", ICCAD 2024) does: a clean-room reimplementation, not a port.

Inputs as attar.route.router (the evaluation router, d.global_route()): OpenROAD's gcell grid and per-layer edge
capacities, grt's pins (on-grid position and connection layer) and grt's Steiner trees (Prim-Dijkstra, alpha 0.3).
Its routes are a GlobalRoutes as the evaluation router's: d.timing(routes=routes) times them.

1. Cost model (CUGR 2.0's): per routing layer and gcell edge, a wire costs wl + short_l x logistic(slope x (capacity
   - demand)) (short_l when the capacity is below one track) + history + present overflow (step 3); units: one gcell
   of wire = 1 (CUGR's 0.5 per M2 pitch scaled by the gcell size), a via via_cost (CUGR's 4 in those units: 8 M2
   pitches / gcell), short_l 500 x layer pitch / M2 pitch (CUGR's 500 per pitch^2 of short area, the wire width taken
   as half the pitch). A via also pays via_area x the congestion part of the adjacent edges' cost on both its layers
   (CUGR's min-area wire estimate; the IR has no min-area rule, so the fraction is a parameter, and vias add no
   demand). Prefix sums along every track row make a straight wire's cost on any layer O(1).
2. 3D pattern routing: each net's tree rooted at its driver; each tree edge child -> parent takes one of K candidate
   paths of up to three legs (HVH with a middle column, VHV with a middle row; the two L-shapes, or a straight wire,
   first; Z-shapes and shifted straight runs within `margin` gcells in the rip-up stage). Dynamic programming over the
   layers (CUGR's): cost(node, l) is the cheapest routing of the node's subtree when its wire to the parent leaves on
   layer l; a node's via stack spans [lo, hi] covering its pins' layers, l and every child's wire layer (minimised over
   all spans, a range-min per child over its wire layers); each bend of a path a via stack between its two layers. The
   DP runs over all nets of a batch at once, tree level by tree level (deepest first), and the traceback root down.
3. Nets go in batches by half perimeter (small first, as CUGR's order); each batch sees the demand of the earlier
   ones. Then rip-up and reroute (CUGR 2.0's second stage, with Z / shifted candidates instead of its trunk detours):
   negotiated as PathFinder: per round, in hashed batches, the batch's nets with a wire over an overflowing edge are
   ripped up and routed again with the augmented candidates against all the others, with history cost on overflowing
   edges and a present-overflow cost pres x (demand + 1 - capacity) whose weight grows per round.
4. Maze (CUGR's third stage, on the full grid window instead of its sparsified one, on the CPU in worker processes),
   when negotiation stalls: in hashed batches, nets still over an overflowing edge get a new tree: on the 2D view of
   the present costs (per edge its cheapest layer's), within the pins' box widened by maze_margin, grown from the
   root pin by shortest paths with a via's cost per bend (scipy Dijkstra over (gcell, direction) states); its pins,
   branch points and bends are the nodes of the layer DP; then more negotiation.
5. The result is the routing state of the lowest overflow seen (a maze round can make things worse: the next one
   starts from that state too).
6. Routes: per leg a planar segment between gcell centers, per node / bend its via stack (unit vias, duplicates
   merged); nets within one gcell as the evaluation router (attar.route.router._routes_from_3d).
Not done (future work): a GPU maze (sweep / coarse-to-fine), CUGR's Steiner point movement and edge shifting, via
demand on the edges, incremental routing (previous=).
"""
import time

import numpy as np
import torch

from .._d2h import numpy as _d2h        # (large copies through pre-touched host pages)
from ..route.router import GRT_ALPHA, _hash, _net_branches, _routes_from_3d, _setup, grt_pin_roles

INF = float('inf')
try:                                                 # without Triton, on a GPU too: the torch / CPU paths
    import triton  # noqa: F401
    _HAS_TRITON = True
except ImportError:
    _HAS_TRITON = False
# on a GPU (module switches, for A/B runs): _TRITON_DP False: the CPU path's torch DP, costs and commits; _DP_FP32: the
# Triton DP's sums in single precision (~7% faster but worse on congested designs: des_perf_a overflow +8%);
# _TRITON_MAZE False: the CPU maze
_TRITON_DP = _HAS_TRITON
_DP_FP32 = False
_TRITON_MAZE = _HAS_TRITON

class _Grid3D:
    """Per routing layer, capacity / demand / history of every gcell edge: horizontal [L][ny][nx - 1], vertical
    [L][ny - 1][nx] (L = the top routing layer + 1; layers outside the range or of the other direction: capacity 0,
    never used), and the cost prefix sums the DP reads."""

    def __init__(self, g, h3, v3, dev, wl, via_cost, short, slope, via_area):
        lo0, hi0 = g['layers']
        self.L = L = hi0 + 1
        self.nx, self.ny, self.dev = g['nx'], g['ny'], dev
        horiz = np.asarray(g['horizontal']).astype(bool)[:L]
        okl = (np.arange(L) >= lo0) & (np.arange(L) <= hi0)
        self.okh = torch.as_tensor(okl & horiz, device=dev)                         # layers for horizontal wires
        self.okv = torch.as_tensor(okl & ~horiz, device=dev)
        self.ch = torch.as_tensor(h3[:L], dtype=torch.float32, device=dev)
        self.cv = torch.as_tensor(v3[:L], dtype=torch.float32, device=dev)
        self.ch, self.cv = self.ch.contiguous(), self.cv.contiguous()
        self.dh, self.dv = torch.zeros_like(self.ch), torch.zeros_like(self.cv)
        self.hh, self.hv = torch.zeros_like(self.ch), torch.zeros_like(self.cv)
        self.wl, self.via_cost, self.slope, self.via_area = wl, via_cost, slope, via_area
        self.short = torch.as_tensor(short, dtype=torch.float32, device=dev)[:L]
        self.pres = 0.0
        self.full_costs = True
        self.no_route = torch.zeros((), dtype=torch.bool, device=dev)       # (a root with no finite cost: checked last)

    def costs(self):
        """The prefix sums of the edge costs per layer row (PH [L][ny][nx], PV [L][nx][ny]) and of the via costs up the
        layers per gcell (VC [L][ny][nx])."""
        L, nx, ny, dev = self.L, self.nx, self.ny, self.dev
        if dev.type == 'cuda' and _TRITON_DP:
            from . import cugr_triton
            return cugr_triton.costs(self)
        sh = self.short[:, None, None]
        one = torch.ones((), device=dev)
        con_h = sh * torch.where(self.ch < 1, one, torch.sigmoid(-self.slope * (self.ch - self.dh)))
        con_v = sh * torch.where(self.cv < 1, one, torch.sigmoid(-self.slope * (self.cv - self.dv)))
        con_h = con_h * self.okh[:, None, None]; con_v = con_v * self.okv[:, None, None]
        log_h, log_v = con_h, con_v                     # (the vias' term: without the negotiation's, below)
        # negotiation: pres x the overflow one more wire would make (0 in the first pass)
        if self.pres:
            con_h = con_h + self.pres * (self.dh + 1 - self.ch).clamp(min=0) * self.okh[:, None, None]
            con_v = con_v + self.pres * (self.dv + 1 - self.cv).clamp(min=0) * self.okv[:, None, None]
        eh = (self.wl + con_h + self.hh).double(); ev = (self.wl + con_v + self.hv).double()
        self.eh, self.ev = eh, ev
        self.PH = torch.cat([torch.zeros(L, ny, 1, dtype=eh.dtype, device=dev), eh.cumsum(2)], 2)
        self.PV = torch.cat([torch.zeros(L, nx, 1, dtype=ev.dtype, device=dev), ev.transpose(1, 2).cumsum(2)], 2)
        # a via between l and l + 1 at a gcell: via_cost + via_area x the mean logistic congestion cost of the edges
        # on both sides of the gcell on each of the two layers (not their overflow cost: vias add no demand, and
        # a blocked layer must not price the vias to the free layers above it out)
        side = torch.zeros(L, ny, nx, device=dev)
        if self.via_area and nx > 1:
            s = torch.zeros(L, ny, nx, device=dev); n = torch.zeros(1, ny, nx, device=dev)
            s[:, :, 1:] += log_h; s[:, :, :-1] += log_h; n[:, :, 1:] += 1; n[:, :, :-1] += 1
            side += s / n.clamp(min=1)
        if self.via_area and ny > 1:
            s = torch.zeros(L, ny, nx, device=dev); n = torch.zeros(1, ny, nx, device=dev)
            s[:, 1:, :] += log_v; s[:, :-1, :] += log_v; n[:, 1:, :] += 1; n[:, :-1, :] += 1
            side += s / n.clamp(min=1)
        step = self.via_cost + self.via_area * (side[:-1] + side[1:])
        self.VC = torch.cat([torch.zeros(1, ny, nx, device=dev), step.cumsum(0)], 0).double()

    def leg(self, hz, line, a, b):
        """Per leg (n,) its cost on every layer (n, L): inf on layers that cannot carry it; 0 if a == b."""
        lo, hi = torch.minimum(a, b), torch.maximum(a, b)
        L, nx, ny = self.L, self.nx, self.ny
        PH, PV = self.PH.view(L, -1), self.PV.view(L, -1)
        lh = line.clamp(max=ny - 1); lv = line.clamp(max=nx - 1)
        ch = (PH[:, lh * nx + hi.clamp(max=nx - 1)] - PH[:, lh * nx + lo.clamp(max=nx - 1)]).T
        cv = (PV[:, lv * ny + hi.clamp(max=ny - 1)] - PV[:, lv * ny + lo.clamp(max=ny - 1)]).T
        c = torch.where(hz[:, None], torch.where(self.okh[None], ch, INF), torch.where(self.okv[None], cv, INF))
        return torch.where((lo == hi)[:, None], torch.zeros_like(c), c)

    def vias(self, x, y):
        """Per gcell (n,) the via cost prefix up the layers (n, L)."""
        return self.VC.view(self.L, -1)[:, y * self.nx + x].T

    def commit(self, hz, line, a, b, layer, sign):
        """Add (sign 1) or remove (-1) the demand of wires (hz, line, a, b, layer); zero-length ones add nothing."""
        lo, hi = torch.minimum(a, b), torch.maximum(a, b)
        for h, dem in ((True, self.dh), (False, self.dv)):
            w = ((hz == h) & (lo < hi)).float() * float(sign)              # (no host sync: masked wires add 0)
            rows, n = (self.ny, self.nx) if h else (self.nx, self.ny)
            dd = torch.zeros(self.L * rows * (n + 1), device=self.dev)
            base = (layer * rows + line.clamp(max=rows - 1)) * (n + 1)
            dd.index_add_(0, base + lo.clamp(max=n), w); dd.index_add_(0, base + hi.clamp(max=n), -w)
            u = dd.view(self.L, rows, n + 1).cumsum(2)[:, :, :n - 1]
            dem += u if h else u.transpose(1, 2)

    def over_prefix(self):
        """Per layer row, prefix counts of the edges used beyond capacity ([L][ny][nx], [L][nx][ny])."""
        L, nx, ny, dev = self.L, self.nx, self.ny, self.dev
        oh = (self.dh > self.ch).float(); ov = (self.dv > self.cv).float().transpose(1, 2)
        return (torch.cat([torch.zeros(L, ny, 1, device=dev), oh.cumsum(2)], 2),
                torch.cat([torch.zeros(L, nx, 1, device=dev), ov.cumsum(2)], 2))

    def legs_over(self, hz, line, a, b, layer, OP):
        """Per wire: the number of its edges used beyond capacity."""
        lo, hi = torch.minimum(a, b), torch.maximum(a, b)
        nx, ny = self.nx, self.ny
        OH, OV = OP[0].view(-1), OP[1].view(-1)
        lh = line.clamp(max=ny - 1); lv = line.clamp(max=nx - 1)
        bh = (layer * ny + lh) * nx; bv = (layer * nx + lv) * ny
        ch = OH[bh + hi.clamp(max=nx - 1)] - OH[bh + lo.clamp(max=nx - 1)]
        cv = OV[bv + hi.clamp(max=ny - 1)] - OV[bv + lo.clamp(max=ny - 1)]
        return torch.where(hz, ch, cv)

    def overflow(self):
        """(3D: per layer edge ceil(demand - capacity) summed; 2D: per direction, capacities and demands summed over
        the layers; max 3D)."""
        oh = (self.dh - self.ch).clamp(min=0); ov = (self.dv - self.cv).clamp(min=0)
        o3 = float(torch.ceil(oh).sum() + torch.ceil(ov).sum())
        o2 = float(torch.ceil((self.dh.sum(0) - self.ch.sum(0)).clamp(min=0)).sum()
                   + torch.ceil((self.dv.sum(0) - self.cv.sum(0)).clamp(min=0)).sum())
        mx = float(max(oh.max(), ov.max())) if oh.numel() and ov.numel() else 0.0
        return o3, o2, mx

    def add_history(self, amount):
        self.hh += amount * (self.dh > self.ch)
        self.hv += amount * (self.dv > self.cv)
        self.full_costs = True


def _h2d(a, dev):
    """A host array on dev; to a GPU through pinned memory without a stream sync (the copy is queued)."""
    t = torch.from_numpy(np.ascontiguousarray(a))
    return t.pin_memory().to(dev, non_blocking=True) if dev.type == 'cuda' else t.to(dev)


def _trees(e, enet, gp, play, p_net, ok, drv, E, nx, ny, L):
    """The routing trees: per node (a distinct gcell of a net's tree) its net, x, y, pin layer range [fl, fh] (0-based;
    a Steiner point: [L - 1, 0], no constraint), parent (-1 at the root: the driver's gcell) and depth. Nodes grouped
    by net. Also per pin its node (-1: its net is not routed by a tree)."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import breadth_first_order
    k0 = (enet * ny + e[:, 1]) * nx + e[:, 0]
    k1 = (enet * ny + e[:, 3]) * nx + e[:, 2]
    keys, inv = np.unique(np.concatenate([k0, k1]), return_inverse=True)
    N = len(keys)
    u, v = inv[:len(e)], inv[len(e):]
    net = keys // (nx * ny); x = keys % nx; y = (keys // nx) % ny
    # pins -> nodes; the root: a driver pin's node (the last driver, as grt), else the net's first pin's
    pk = (p_net * ny + gp[:, 1]) * nx + gp[:, 0]
    j = np.searchsorted(keys, pk).clip(max=max(N - 1, 0))
    pnode = np.where(ok & (N > 0) & (keys[j] == pk), j, -1)
    fl = np.full(N, L - 1, np.int64); fh = np.zeros(N, np.int64)
    hp = pnode >= 0
    pl = np.clip(play - 1, 0, L - 1)
    np.minimum.at(fl, pnode[hp], pl[hp]); np.maximum.at(fh, pnode[hp], pl[hp])
    routed = np.zeros(E, bool); routed[net] = True
    first = np.full(E, -1, np.int64)
    idx = np.nonzero(hp)[0]
    first[p_net[idx[::-1]]] = pnode[idx[::-1]]                      # the net's first pin with a node
    dv = idx[np.asarray(drv, bool)[idx]]
    last = np.full(E, -1, np.int64); last[p_net[dv]] = pnode[dv]   # the last driver's node
    root = np.where(last >= 0, last, first)
    nets = np.nonzero(routed)[0]
    r = root[nets]
    # one BFS over the forest from a super root linked to every root; a part of a net's tree not reached from its
    # root (not seen with grt's trees) gets an edge from the root
    S = N
    a_ = np.concatenate([u, v, np.full(len(nets), S)]); b_ = np.concatenate([v, u, r])
    for _ in range(64):
        A = coo_matrix((np.ones(len(a_), np.int8), (a_, b_)), shape=(N + 1, N + 1)).tocsr()
        order, pred = breadth_first_order(A, S, directed=True, return_predecessors=True)
        if len(order) == N + 1:
            break
        seen = np.zeros(N + 1, bool); seen[order] = True
        miss = np.nonzero(~seen[:N])[0]
        _, first_miss = np.unique(net[miss], return_index=True)
        m = miss[first_miss]                                          # per net, one node not reached
        a_ = np.concatenate([a_, root[net[m]], m]); b_ = np.concatenate([b_, m, root[net[m]]])
    parent = pred[:N].astype(np.int64)
    parent[parent == S] = -1
    if len(order) != N + 1:
        raise RuntimeError('cugr: %d tree nodes unreachable from their net roots' % (N + 1 - len(order)))
    depth = np.zeros(N, np.int64)
    for n_ in order[1:]:                       # BFS order: a parent before its children
        p = parent[n_]
        if p >= 0:
            depth[n_] = depth[p] + 1
    return {'net': net, 'x': x, 'y': y, 'fl': fl, 'fh': fh, 'parent': parent, 'depth': depth}, pnode


def _candidates(px, py, cx, cy, nx, ny, margin, zk):
    """Per tree edge (parent p, child c) its candidate paths (n, K): type (0 HVH: middle column, 1 VHV: middle row),
    middle, valid. Slot 0: HVH through c's column (an L, or the straight wire); slot 1: VHV through c's row (the other
    L; invalid for a straight wire). zk > 0: zk more of each type with the middle spread over the box widened by margin
    (Z-shapes; for a straight wire, the run shifted sideways)."""
    dev = px.device
    st_h = py == cy; st_v = px == cx
    diag = ~st_h & ~st_v
    typ = [torch.zeros_like(px), torch.ones_like(px)]
    mid = [cx, cy]
    val = [torch.ones_like(diag), diag]
    if zk > 0:
        j = torch.arange(zk, device=dev)
        for t, (a, b, n) in enumerate(((px, cx, nx), (py, cy, ny))):
            lo = (torch.minimum(a, b) - margin).clamp(min=0); hi = (torch.maximum(a, b) + margin).clamp(max=n - 1)
            w = hi - lo + 1
            m = torch.where(w[:, None] > zk, lo[:, None] + (j[None] * (w[:, None] - 1)) // max(zk - 1, 1),
                            lo[:, None] + j[None])
            v = j[None] < w[:, None]
            # HVH (t 0) on a horizontal straight wire, VHV on a vertical one: they fold back on themselves
            v = v & ~(st_h if t == 0 else st_v)[:, None]
            m = torch.minimum(m, hi[:, None])
            for k in range(zk):
                typ.append(torch.full_like(px, t)); mid.append(m[:, k]); val.append(v[:, k])
    return torch.stack(typ, 1), torch.stack(mid, 1), torch.stack(val, 1)


def _geometry(px, py, cx, cy, typ, mid):
    """The three legs of each path (hz, line, a, b) and its two bends (x, y), all (n,) tensors."""
    t0 = typ == 0
    w = torch.where
    l1 = (t0, w(t0, py, px), w(t0, px, py), mid)
    l2 = (~t0, mid, w(t0, py, px), w(t0, cy, cx))
    l3 = (t0, w(t0, cy, cx), mid, w(t0, cx, cy))
    b1 = (w(t0, mid, px), w(t0, py, mid))
    b2 = (w(t0, mid, cx), w(t0, cy, mid))
    return (l1, l2, l3), (b1, b2)


class _Batch:
    """The DP over the trees of a batch of nets: nodes (local indices) sorted by depth."""

    def __init__(self, G, T, nodes, margin, zk, chunk):
        """nodes: whole trees, ascending."""
        dev = G.dev
        self.G, self.dev = G, dev
        dep = T['depth'][nodes]
        o = np.argsort(dep, kind='stable')
        srt = nodes
        nodes = nodes[o]
        self.nodes = nodes
        n = len(nodes)
        inv = np.empty(n, np.int64); inv[o] = np.arange(n)
        par = T['parent'][nodes]
        self.par = np.where(par >= 0, inv[np.searchsorted(srt, np.maximum(par, 0)).clip(max=max(n - 1, 0))], -1)
        self.dep = dep = dep[o]
        self.net = T['net'][nodes]
        # children lists (CSR, by local index)
        nr = self.par >= 0
        ci = np.nonzero(nr)[0]
        oo = np.argsort(self.par[ci], kind='stable')
        sp = self.par[ci][oo]
        self._ci, self._oo, self._sp = ci, oo, sp
        cnt = np.bincount(sp, minlength=n) if len(ci) else np.zeros(n, np.int64)
        # level boundaries
        self.levels = []
        if n:
            b = np.r_[0, np.flatnonzero(np.diff(dep)) + 1, n]
            self.levels = [(int(dep[b[i]]), int(b[i]), int(b[i + 1])) for i in range(len(b) - 1)]
        # one host -> device copy: x, y, fl, fh, parent, the global indices, children pointers and indices
        buf = _h2d(np.concatenate([T['x'][nodes], T['y'][nodes], T['fl'][nodes], T['fh'][nodes], self.par, nodes,
                                   np.r_[0, np.cumsum(cnt)], ci[oo]]).astype(np.int64), dev)
        self.x, self.y, self.fl, self.fh, self.parent, self.gidx = (buf[k * n:(k + 1) * n] for k in range(6))
        self.cptr = buf[6 * n:7 * n + 1]
        self.cidx = buf[7 * n + 1:]
        self.margin, self.zk, self.chunk = margin, zk, chunk

    def run(self):
        """The DP, then the traceback: per node its layer (to the parent; the root's: its best), span, and per edge
        the candidate and its legs' layers. On a GPU: the Triton kernels of cugr_triton (the same DP)."""
        G, dev = self.G, self.dev
        if dev.type == 'cuda' and _TRITON_DP and len(self.nodes):
            from . import cugr_triton
            cost, slo, shi, lay, self.l1, self.l2, self.ctyp, self.cmid = cugr_triton.run(self, self.margin, self.zk,
                                                                                         _DP_FP32)
            self.lay = lay
            G.no_route = G.no_route | (torch.isinf(cost.min(1).values) & (self.parent < 0)).any()   # (no sync)
            self.slo = slo.gather(1, lay[:, None]).squeeze(1); self.shi = shi.gather(1, lay[:, None]).squeeze(1)
            return
        # sibling rank (children of one parent added to its sums one rank at a time: no colliding adds)
        ci, oo, sp = self._ci, self._oo, self._sp
        rank = np.zeros(len(self.nodes), np.int64)
        if len(ci):
            st = np.r_[True, sp[1:] != sp[:-1]]
            rank[ci[oo]] = np.arange(len(ci)) - np.nonzero(st)[0][np.cumsum(st) - 1]
        self.rank = rank
        # candidates of every non-root node's edge to its parent
        pp = self.parent.clamp(min=0)
        self.px, self.py = self.x[pp], self.y[pp]
        self.typ, self.mid, self.val = _candidates(self.px, self.py, self.x, self.y, G.nx, G.ny, self.margin, self.zk)
        self.val = self.val & (self.parent >= 0)[:, None]
        self.K = self.typ.shape[1]
        L, K = G.L, self.K
        n = len(self.nodes)
        cost = torch.full((n, L), INF, dtype=torch.float64, device=dev)
        slo = torch.zeros(n, L, dtype=torch.long, device=dev); shi = torch.zeros_like(slo)
        S = torch.zeros(n, L, L, dtype=torch.float64, device=dev)
        RMa = torch.zeros(n, L, L, dtype=torch.uint8, device=dev)
        bk = torch.zeros(n, L, dtype=torch.long, device=dev)
        a1 = torch.zeros(n, K, L, dtype=torch.uint8, device=dev); a2 = torch.zeros_like(a1)
        Vn = G.vias(self.x, self.y)
        ar = torch.arange(L, device=dev)
        le = ar[:, None] <= ar[None, :]                                    # [lo][hi], [lo][l]: lo below
        rank_t = torch.as_tensor(self.rank, device=dev)
        for dpt, s, e in reversed(self.levels):
            I = torch.arange(s, e, device=dev)
            # node DP: tot[lo, hi] = vias lo..hi + children's range minima; spans must cover the pins' layers
            tot = Vn[I, None, :] - Vn[I, :, None] + S[s:e]
            okm = (le[None] & (ar[None, :, None] <= self.fl[I, None, None])
                   & (ar[None, None, :] >= self.fh[I, None, None]))
            tot = torch.where(okm, tot, INF)
            r, ra = torch.cummin(tot.flip(-1), -1)
            r = r.flip(-1); ra = (L - 1) - ra.flip(-1)                     # R[lo, l] = min over hi >= l
            r = torch.where(le[None], r, INF)
            c, la = r.min(1)                                               # over lo <= l
            cost[s:e] = c; slo[s:e] = la; shi[s:e] = ra.gather(1, la[:, None, :]).squeeze(1)
            if dpt == 0:
                continue
            # edge DP: per candidate path, its legs and bends, child cost at the far end
            step = max(1, self.chunk // (K * L * L))
            for c0 in range(s, e, step):
                c1 = min(e, c0 + step)
                J = torch.arange(c0, c1, device=dev)
                m = len(J)
                rep = lambda v: v[J, None].expand(m, K).reshape(-1)  # noqa: E731
                legs, bends = _geometry(rep(self.px), rep(self.py), rep(self.x), rep(self.y),
                                        self.typ[J].reshape(-1), self.mid[J].reshape(-1))
                W = [G.leg(*lg) for lg in legs]
                V1, V2 = G.vias(*bends[0]), G.vias(*bends[1])
                A3 = W[2] + cost[J][:, None, :].expand(m, K, L).reshape(-1, L)
                B2, g2 = ((V2[:, None, :] - V2[:, :, None]).abs() + A3[:, None, :]).min(2)   # [l2] min over l3
                A2 = W[1] + B2
                B1, g1 = ((V1[:, None, :] - V1[:, :, None]).abs() + A2[:, None, :]).min(2)   # [l1] min over l2
                link = (W[0] + B1).view(m, K, L)
                link = torch.where(self.val[J][:, :, None], link, INF)
                Mc, kk = link.min(1)                                       # [m, L]
                bk[c0:c1] = kk
                a1[c0:c1] = g1.view(m, K, L).to(torch.uint8); a2[c0:c1] = g2.view(m, K, L).to(torch.uint8)
                RM = torch.full((m, L, L), INF, dtype=torch.float64, device=dev)
                for lo in range(L):
                    cm, ca = torch.cummin(Mc[:, lo:], 1)
                    RM[:, lo, lo:] = cm
                    RMa[c0:c1, lo, lo:] = (ca + lo).to(torch.uint8)
                pj = self.parent[J]; rj = rank_t[J]
                for rk in range(int(self.rank[c0:c1].max()) + 1):
                    sel = rj == rk
                    S[pj[sel]] += RM[sel]
        # traceback, root down
        lay = torch.zeros(n, dtype=torch.long, device=dev)
        l1 = torch.zeros(n, dtype=torch.long, device=dev); l2 = torch.zeros_like(l1); k_ = torch.zeros_like(l1)
        for dpt, s, e in self.levels:
            if dpt == 0:
                lay[s:e] = cost[s:e].argmin(1)
                continue
            I = torch.arange(s, e, device=dev)
            p = self.parent[I]
            plo, phi = slo[p, lay[p]], shi[p, lay[p]]
            x1 = RMa[I, plo, phi].long()
            kk = bk[I, x1]
            x2 = a1[I, kk, x1].long()
            x3 = a2[I, kk, x2].long()
            l1[s:e], l2[s:e], lay[s:e], k_[s:e] = x1, x2, x3, kk
        nr = self.parent >= 0
        if bool(torch.isinf(cost[~nr].gather(1, lay[~nr, None])).any()):
            raise RuntimeError('cugr: a net has no finite-cost route (no routing layer of a direction?)')
        self.lay, self.l1, self.l2 = lay, l1, l2
        self.slo = slo.gather(1, lay[:, None]).squeeze(1); self.shi = shi.gather(1, lay[:, None]).squeeze(1)
        ar_n = torch.arange(n, device=dev)
        self.ctyp, self.cmid = self.typ[ar_n, k_], self.mid[ar_n, k_]


class _Solution:
    """The routes of every tree node (global node index): its span and, for non-roots, the path to its parent."""

    def __init__(self, N, dev):
        z = lambda: torch.zeros(N, dtype=torch.long, device=dev)  # noqa: E731
        self.slo, self.shi, self.l1, self.l2, self.l3, self.typ, self.mid = z(), z(), z(), z(), z(), z(), z()

    def grow(self, N):
        for k in ('slo', 'shi', 'l1', 'l2', 'l3', 'typ', 'mid'):
            v = getattr(self, k)
            setattr(self, k, torch.cat([v, torch.zeros(N - len(v), dtype=v.dtype, device=v.device)]))

    def store(self, B, gidx):
        self.slo[gidx], self.shi[gidx] = B.slo, B.shi
        self.l1[gidx], self.l2[gidx], self.l3[gidx] = B.l1, B.l2, B.lay
        self.typ[gidx], self.mid[gidx] = B.ctyp, B.cmid


def _legs(T, sol, idx, dev):
    """The legs (hz, line, a, b, layer) of the paths of the non-root nodes idx (global indices, torch)."""
    par = T['parent_t'][idx]
    idx = idx[par >= 0]; par = par[par >= 0]
    x, y = T['x_t'][idx], T['y_t'][idx]
    legs, bends = _geometry(T['x_t'][par], T['y_t'][par], x, y, sol.typ[idx], sol.mid[idx])
    out = []
    for lg, lay in zip(legs, (sol.l1[idx], sol.l2[idx], sol.l3[idx])):
        out.append(lg + (lay, idx))
    return out, bends, idx


def _commit(G, T, sol, idx, sign):
    if G.dev.type == 'cuda' and _TRITON_DP:
        from . import cugr_triton
        return cugr_triton.commit(G, T, sol, idx, sign)
    legs, _, _ = _legs(T, sol, idx, G.dev)
    for hz, line, a, b, lay, _ in legs:
        G.commit(hz, line, a, b, lay, sign)


_MAZE = {}                  # the maze's cost view, set before forking the workers (they inherit it)


def _maze_one(job):
    """One net's maze tree (see _maze_trees): job (net, pins' x, y, fl, fh (the root first), margin, via_cost, L,
    max_states). Returns (net, x, y, fl, fh, parent, depth) arrays, or None."""
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import dijkstra
    n, px, py, pfl, pfh, margin, via_cost, L, max_states = job
    eh, ev, nx, ny = _MAZE['eh'], _MAZE['ev'], _MAZE['nx'], _MAZE['ny']
    x0, x1 = max(0, int(px.min()) - margin), min(nx - 1, int(px.max()) + margin)
    y0, y1 = max(0, int(py.min()) - margin), min(ny - 1, int(py.max()) + margin)
    W, H = x1 - x0 + 1, y1 - y0 + 1
    if 2 * W * H > max_states:
        return None
    cell = np.arange(W * H).reshape(H, W)
    ra, rb, rw = [], [], []
    if W > 1:
        ra.append(2 * cell[:, :-1].ravel()); rb.append(2 * cell[:, 1:].ravel())
        rw.append(eh[y0:y1 + 1, x0:x1].ravel())
    if H > 1:
        ra.append(2 * cell[:-1, :].ravel() + 1); rb.append(2 * cell[1:, :].ravel() + 1)
        rw.append(ev[y0:y1, x0:x1 + 1].ravel())
    ra.append(2 * cell.ravel()); rb.append(2 * cell.ravel() + 1); rw.append(np.full(W * H, via_cost))
    ra, rb, rw = np.concatenate(ra), np.concatenate(rb), np.concatenate(rw)
    A = csr_matrix((np.r_[rw, rw], (np.r_[ra, rb], np.r_[rb, ra])), shape=(2 * W * H, 2 * W * H))
    pc = (py - y0) * W + (px - x0)
    pin_info = {}
    for c, f0, f1 in zip(pc.tolist(), pfl.tolist(), pfh.tolist()):
        o0, o1 = pin_info.get(c, (L - 1, 0))
        pin_info[c] = (min(o0, f0), max(o1, f1))
    rc = int(pc[0])
    tree = {rc}
    adj = {rc: []}
    remaining = set(pc.tolist()) - tree
    while remaining:
        src = np.array(sorted(tree), np.int64)
        dist, pred, _ = dijkstra(A, directed=True, indices=np.r_[2 * src, 2 * src + 1], min_only=True,
                                 return_predecessors=True)
        rem = np.array(sorted(remaining), np.int64)
        dd = np.minimum(dist[2 * rem], dist[2 * rem + 1])
        j = int(np.argmin(dd))
        if not np.isfinite(dd[j]):
            return None
        c = int(rem[j])
        st_ = 2 * c + (0 if dist[2 * c] <= dist[2 * c + 1] else 1)
        path = [c]
        while pred[st_] >= 0:
            st_ = int(pred[st_])
            if st_ // 2 != path[-1]:
                path.append(st_ // 2)
        for u, v in zip(path[:-1], path[1:]):
            adj.setdefault(u, []).append(v); adj.setdefault(v, []).append(u)
        tree.update(path)
        remaining -= tree

    def is_node(c):                         # pins, branch points, ends and bends
        nb = adj.get(c, [])
        if c in pin_info or len(nb) != 2:
            return True
        (u, v) = nb
        return (u // W == c // W) != (v // W == c // W)              # one horizontal, one vertical neighbor
    lid = {rc: 0}
    cells, par, dep = [rc], [-1], [0]
    stack = [(rc, -1, rc)]                                          # (cell, from cell, last node cell)
    while stack:
        c, frm, last = stack.pop()
        for v in adj.get(c, []):
            if v == frm:
                continue
            if is_node(v):
                lid[v] = len(cells)
                cells.append(v); par.append(lid[last]); dep.append(dep[lid[last]] + 1)
                stack.append((v, c, v))
            else:
                stack.append((v, c, last))
    cells = np.asarray(cells, np.int64)
    info = [pin_info.get(c, (L - 1, 0)) for c in cells.tolist()]
    return (n, cells % W + x0, cells // W + y0, np.array([i[0] for i in info], np.int64),
            np.array([i[1] for i in info], np.int64), np.asarray(par, np.int64), np.asarray(dep, np.int64))


def _maze_trees(G, T, nets, margin, via_cost, L, max_pins=256, max_states=1 << 20, workers=0):
    """New trees for nets (CUGR's third stage, without its sparsified grid): per net, on the 2D view of the present
    costs (per gcell edge its cheapest layer's) within the pins' box widened by margin, a tree grown from the root
    pin: each step a shortest path (Dijkstra, a bend costing via_cost: states (gcell, direction)) from the tree to the
    nearest pin not on it. Nodes: pins, branch points and bends; edges straight. Returns the new nodes (net, x, y, fl,
    fh, parent (local), depth) and the nets done (nets with more than max_pins pins or too large a box: left out).
    workers > 1: the nets in that many forked processes (the same trees). On a GPU: cugr_maze's sweeps (the same trees
    up to ties between equal-cost paths)."""
    if G.dev.type == 'cuda' and _TRITON_MAZE:
        from . import cugr_maze
        return cugr_maze.maze_trees(G, T, nets, margin, via_cost, L, max_pins=max_pins, max_states=max_states)
    _MAZE.update(eh=torch.where(G.okh[:, None, None], G.eh, INF).min(0).values.cpu().numpy(),   # [ny][nx - 1]
                 ev=torch.where(G.okv[:, None, None], G.ev, INF).min(0).values.cpu().numpy(),   # [ny - 1][nx]
                 nx=G.nx, ny=G.ny)
    order = np.argsort(T['net'], kind='stable')
    tn = T['net'][order]
    jobs = []
    for n in nets:
        a, b = np.searchsorted(tn, [n, n + 1])
        idx = order[a:b]
        pins = idx[T['fl'][idx] <= T['fh'][idx]]
        roots = idx[T['parent'][idx] < 0]
        if not len(roots) or len(pins) > max_pins:
            continue
        pins = np.r_[roots[0], pins[pins != roots[0]]]
        jobs.append((int(n), T['x'][pins], T['y'][pins], T['fl'][pins], T['fh'][pins], margin, via_cost, L,
                     max_states))
    if workers > 1 and len(jobs) > 1:
        import multiprocessing as mp
        with mp.get_context('fork').Pool(min(workers, len(jobs))) as pool:
            res = pool.map(_maze_one, jobs, chunksize=max(1, len(jobs) // (8 * workers)))
    else:
        res = [_maze_one(j) for j in jobs]
    _MAZE.clear()
    out = {k: [] for k in ('net', 'x', 'y', 'fl', 'fh', 'parent', 'depth')}
    base = 0
    for r in res:
        if r is None:
            continue
        n, x, y, fl, fh, par, dep = r
        k = len(x)
        out['net'].append(np.full(k, n, np.int64)); out['x'].append(x); out['y'].append(y)
        out['fl'].append(fl); out['fh'].append(fh)
        out['parent'].append(np.where(par >= 0, par + base, -1)); out['depth'].append(dep)
        base += k
    res_ = {k: (np.concatenate(v) if v else np.zeros(0, np.int64)) for k, v in out.items()}
    res_['nets'] = np.asarray([r[0] for r in res if r is not None], np.int64)
    return res_


def global_route(d, pos=None, adjustment=None, layers=None, device=None, verbose=True, batches=256, iterations=30,
                 rrr_batches=32, margin=10, zk=21, wl=1.0, via_cost=1.5, short_cost=5.0, slope=1.0, via_area=0.1,
                 hist=0.3, pres=1.0, pres_grow=1.15, pres_max=1000.0, maze_rounds=16, maze_iterations=10,
                 maze_margin=10, maze_grow=4, maze_states=1 << 23, maze_workers=16, maze_batches=64, stall=5,
                 maze_from_best=True, maze_patience=3, maze_stall=4, maze_slack=2.0, maze_time=None, first_zk=0,
                 alpha=None, chunk=1 << 24, rrr_batching='hash', seed=0, detour_rounds=0, detour_iterations=5,
                 detour_ratio=0.25, detour_count=20, detour_batches=None):
    """Route every net of d at pos (default: its placement) as CUGR (see the module docstring). Returns
    (GlobalRoutes, stats); stats as attar.route.router's, where overflow_initial is the 3D overflow after the first
    pattern pass, overflow_2d / overflow_3d the final ones (2D: per direction, layers summed), iterations the
    negotiation rounds, la_rounds 0, seconds_2d the first pass, seconds_layers negotiation and maze; plus nets_ripped
    (per round), nets_mazed and maze_seconds per maze round, maze_best (the lowest overflow so far: before the maze
    rounds, then after each), tree_nodes.
    batches: the first pass's net batches (by half perimeter; each sees the demand of the earlier ones); first_zk: Z
    middles per type in the first pass (0: L-shapes only, as CUGR); iterations / rrr_batches: negotiation rounds at
    most and hashed batches per round; margin / zk: the rip-up candidates' detour (gcells beyond the edge's box) and
    Z middles per type; pres / pres_grow / pres_max / hist: the present-overflow weight and its growth per round,
    the history added per round on an overflowing edge; maze_rounds / maze_iterations / maze_margin / maze_grow /
    maze_states: maze rounds (each followed by maze_iterations negotiation rounds) while overflow remains, the maze
    window's margin in the first round, x maze_grow per round (nets blocked by a wide obstacle find their way around
    it), and its (gcell, direction) states at most; maze_workers: processes for the maze (the same trees);
    maze_batches: hashed batches per maze round, each routed against the ones before it; stall: a negotiation stops
    after that many rounds without a new lowest overflow; maze_from_best: a maze round after one that left more
    overflow than the lowest seen starts from the state of the lowest (the result is that state in any case);
    maze_patience: no more maze rounds after that many when none went below the lowest overflow before them (0: off;
    where the maze helps it has by its 2nd round, where it does not, its later rounds with wide windows are slow);
    maze_stall: no more maze rounds after that many in a row without a new lowest overflow (0: off); maze_slack: no
    more maze rounds once the rounds since the last new lowest overflow took more than maze_slack x the time up to
    it (from the start of global_route; 0: off: on very congested designs the maze cannot repair, superblue18, each
    round costs more than all of the rest, as its window grows); maze_time: seconds the maze stage may take at most,
    checked between its batches (None: no limit; the result is the lowest overflow seen in any case). Cost
    model, in gcells of wire: wl per gcell, via_cost per via, short_cost (one, or per layer; None: CUGR 2.0's 500 x
    layer pitch / M2 pitch) and slope of the logistic congestion term, via_area. The defaults (via 1.5, short 5, not
    CUGR 2.0's contest-tuned 8 pitches and 500) were tuned on ORFS designs for overflow, then vias, then wirelength.
    rrr_batching: 'hash' (each round the nets in rrr_batches hashed batches) or 'boxes' (the round's overflowing nets
    in conflict-free batches as InstantGR: largest first, each into the first batch with no overlapping net box).
    seed: the hashed batches' seed (0: as always; others, for a spread of results on congested designs, where tiny
    differences grow). chunk: elements per DP chunk (memory). alpha: the trees' Prim-Dijkstra alpha (None: grt's,
    0.3; 0.1 on the ORFS designs: wirelength -0.5 to -0.9%, WNS up to 2 ps worse).
    detour_rounds: trunk detour rounds (CUGR 2.0's, see cugr_detour) after the negotiation, before the maze (0: off):
    per round, in detour_batches hashed batches (None: rrr_batches), the nets over an overflowing edge get new trees
    with their congested trunks shifted (stems growing by at most detour_ratio x the trunk's length, detour_count
    shifts tried), then detour_iterations negotiation rounds; stops when a round finds no new lowest overflow."""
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
        via_cost = 8.0 * p2 / tile                          # CUGR 2.0's 4 per via against 0.5 per M2 pitch of wire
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
    nptr = np.searchsorted(T['net'], np.arange(E + 1))          # (the first trees are grouped by net)
    N = len(T['x'])
    hpwl = np.zeros(E, np.int64)
    if N:
        f = nptr[nets]
        hpwl[nets] = (np.maximum.reduceat(T['x'], f) - np.minimum.reduceat(T['x'], f)
                      + np.maximum.reduceat(T['y'], f) - np.minimum.reduceat(T['y'], f))
    nbox = np.zeros((E, 4), np.int64)                           # per net its trees' box (x0, y0, x1, y1)
    if N:
        f = nptr[nets]
        nbox[nets] = np.stack([np.minimum.reduceat(T['x'], f), np.minimum.reduceat(T['y'], f),
                               np.maximum.reduceat(T['x'], f), np.maximum.reduceat(T['y'], f)], 1)
    t_tree = time.time() - t0
    G = _Grid3D(g, h3, v3, dev, wl, via_cost, short_cost, slope, via_area)
    G.pres = pres
    sol = _Solution(N, dev)
    st = {'alive': torch.ones(N, dtype=torch.bool, device=dev)}

    def alive_idx():
        return torch.nonzero(st['alive']).flatten()

    def route(net_list, nb, zk_):
        o = net_list[np.argsort(hpwl[net_list], kind='stable')]
        nb = max(1, min(nb, len(o)))
        for bi in range(nb):
            sel = o[bi * len(o) // nb:(bi + 1) * len(o) // nb]
            if not len(sel):
                continue
            nodes = net_nodes(sel)
            G.costs()
            B = _Batch(G, T, nodes, margin, zk_, chunk)
            B.run()
            sol.store(B, B.gidx)
            _commit(G, T, sol, B.gidx, 1)

    def net_index_add(nets, n0):
        """net_nodes' index after the nodes of the nets (ascending) died and the nodes n0.. (theirs now) were added."""
        _, order, tn = st['by_net']
        a = np.searchsorted(tn, nets, 'left'); b = np.searchsorted(tn, nets, 'right')
        d = np.zeros(len(tn) + 1, np.int64)
        np.add.at(d, a, 1); np.add.at(d, b, -1)
        keep = np.cumsum(d[:-1]) == 0
        order, tn = order[keep], tn[keep]
        nn = T['net'][n0:]
        o = np.argsort(nn, kind='stable')
        pos = np.searchsorted(tn, nn[o])
        st['by_net'] = (T['net'], np.insert(order, pos, n0 + o), np.insert(tn, pos, nn[o]))

    def net_nodes(sel):
        """The tree nodes of the nets sel, ascending (T's nodes by net, cached until T changes)."""
        if st.get('by_net') is None or st['by_net'][0] is not T['net']:
            order = np.argsort(T['net'], kind='stable')
            st['by_net'] = (T['net'], order, T['net'][order])
        _, order, tn = st['by_net']
        a = np.searchsorted(tn, sel, 'left'); b = np.searchsorted(tn, sel, 'right')
        ln = b - a
        if not ln.sum():
            return np.zeros(0, np.int64)
        start = np.repeat(a - np.r_[0, np.cumsum(ln)[:-1]], ln)
        return np.sort(order[start + np.arange(int(ln.sum()))])

    def bad_nets(idx=None):
        """The nets (of the nodes idx, global, torch; default: all) with a wire over an edge used beyond capacity,
        ascending."""
        idx = alive_idx() if idx is None else idx
        if dev.type == 'cuda' and _TRITON_DP:
            from . import cugr_triton
            bad = torch.zeros(E, dtype=torch.uint8, device=dev)        # (per net: one of its paths is over)
            bad.scatter_reduce_(0, T['net_t'][idx], cugr_triton.over(G, T, sol, idx).to(torch.uint8), 'amax')
            return torch.nonzero(bad).flatten().cpu().numpy()
        OP = G.over_prefix()
        legs, _, _ = _legs(T, sol, idx, dev)
        bad = torch.zeros(len(T['x']), dtype=torch.bool, device=dev)
        for hz, line, a, b, lay, ii in legs:
            bad[ii] |= G.legs_over(hz, line, a, b, lay, OP) > 0
        return np.unique(T['net'][_d2h(bad)])

    def rip(bn):
        _commit(G, T, sol, _h2d(net_nodes(bn), dev), -1)                     # (a dead node's net is -1)

    net_hash = _hash(np.arange(E, dtype=np.int64), seed)

    def box_batches(bn, hb):
        """Conflict-free batches (InstantGR): the nets bn, largest box first, each into the first batch none of
        whose nets' boxes (on a coarse grid) overlap its own; a net that fits nowhere keeps its hashed batch. Every
        other net: batch -1 (not checked this round)."""
        B = max(1, rrr_batches)
        out = np.full(E, -1, np.int64)
        s_ = max(1, -(-max(nx, ny) // 256))
        occ = np.zeros((B, -(-ny // s_), -(-nx // s_)), bool)
        bx = nbox[bn] // s_
        for i in np.argsort(-hpwl[bn], kind='stable'):
            x0_, y0_, x1_, y1_ = bx[i]
            free = ~occ[:, y0_:y1_ + 1, x0_:x1_ + 1].any((1, 2))
            b = int(np.argmax(free)) if free.any() else int(hb[bn[i]])
            occ[b, y0_:y1_ + 1, x0_:x1_ + 1] = True
            out[bn[i]] = b
        return out
    log = {'it': 0, 'ripped': [], 'pres': pres, 'mazed': [], 'best': (INF, None), 'maze_best': [], 'maze_sec': [],
           'detour': [], 'detour_best': []}

    def save():
        """The routing state (trees, their routes, the demand); history and pres are not part of it."""
        return (dict(T, net=T['net'].copy()), {k: getattr(sol, k).clone() for k in sol.__dict__},
                st['alive'].clone(), G.dh.clone(), G.dv.clone())

    def restore(s):
        T_, sol_, alive, dh, dv = s
        T.clear(); T.update(T_); T['net'] = T_['net'].copy()
        for k, v in sol_.items():
            setattr(sol, k, v.clone())
        st['alive'] = alive.clone(); G.dh.copy_(dh); G.dv.copy_(dv); G.full_costs = True

    def keep_best(o3):
        if o3 < log['best'][0]:
            log['best'] = (o3, save())

    tm = {'rrr': 0.0, 'maze': 0.0, 'maze_layers': 0.0, 'detour': 0.0}

    def replace_trees(new):
        """The nets new['nets'] get the trees new (net, x, y, fl, fh, parent (local), depth): their old nodes die."""
        old = net_nodes(new['nets'])                         # (the nets' old trees: dead, net -1)
        old_t = _h2d(old, dev)
        st['alive'][old_t] = False
        T['net'][old] = -1
        n0 = len(T['x'])
        new['parent'] = np.where(new['parent'] >= 0, new['parent'] + n0, -1)
        for k in ('net', 'x', 'y', 'fl', 'fh', 'depth', 'parent'):
            T[k] = np.concatenate([T[k], new[k]])
        upd = _h2d(np.concatenate([new[k] for k in ('x', 'y', 'parent', 'net')]), dev).view(4, -1)
        for k, v in zip(('x', 'y', 'parent', 'net'), upd):      # (new tensors: saved states share the old)
            T[k + '_t'] = torch.cat([T[k + '_t'], v])
        T['net_t'][old_t] = -1
        net_index_add(np.sort(new['nets']), n0)
        st['alive'] = torch.cat([st['alive'], torch.ones(len(new['x']), dtype=torch.bool, device=dev)])
        sol.grow(len(T['x']))

    def clock():
        if dev.type == 'cuda':
            torch.cuda.synchronize(dev)
        return time.time()

    def negotiate(rounds):
        """Rounds of negotiated rip-up and reroute (as attar.route's): in hashed batches, the nets of the batch
        over an overflowing edge are ripped up and routed again against all the others; history cost on the
        overflowing edges, the present-overflow weight growing per round. Stops early when the overflow has not gone
        below its best for `stall` rounds (the maze stage takes over)."""
        best, since = INF, 0
        t_ = clock()
        for _ in range(rounds):
            o3, _, mx = G.overflow()
            it = log['it']
            if verbose and (it < 3 or it % 5 == 4 or o3 <= 0):
                print('  cugr: round %d overflow 3D %d (max %d)' % (it, o3, mx))
            if o3 <= 0:
                break
            keep_best(o3)
            if o3 < best:
                best, since = o3, 0
            else:
                since += 1
                if stall and since >= stall:
                    if verbose:
                        print('  cugr: round %d overflow 3D %d: no progress in %d rounds' % (it, o3, stall))
                    break
            G.add_history(hist)
            G.pres = log['pres']
            n_rip = 0
            hb = (net_hash + it * 7919) % max(1, rrr_batches)
            if rrr_batching == 'boxes':
                hb = box_batches(bad_nets(), hb)
            an = _d2h(alive_idx())                          # (per batch, only its nets' nodes are checked)
            ab = hb[T['net'][an]]
            o_ = np.argsort(ab.astype(np.int16) if rrr_batches < (1 << 15) else ab, kind='stable')   # (radix sort)
            bptr = np.searchsorted(ab[o_], np.arange(max(1, rrr_batches) + 1))
            an_t = _h2d(an[o_], dev)                        # (one copy; the batches are slices of it)
            for b in range(max(1, rrr_batches)):
                if bptr[b] == bptr[b + 1]:
                    continue
                bn = bad_nets(an_t[bptr[b]:bptr[b + 1]])
                if not len(bn):
                    continue
                n_rip += len(bn)
                rip(bn)
                route(bn, 1, zk)
            log['ripped'].append(n_rip)
            log['pres'] = min(pres_max, log['pres'] * pres_grow)
            log['it'] += 1
        tm['rrr'] += clock() - t_

    route(nets, batches, first_zk)
    if dev.type == 'cuda':
        torch.cuda.synchronize(dev)
    t_2d = time.time() - t0
    ov0, _, _ = G.overflow()
    negotiate(iterations)
    if detour_rounds:
        from . import cugr_detour
        pin_info = (gp, play, p_net, ok, drv, E, L, _trees)
        db = max(1, rrr_batches if detour_batches is None else detour_batches)
        for dr in range(detour_rounds):
            o3 = G.overflow()[0]
            if o3 <= 0:
                break
            keep_best(o3)
            if o3 > log['best'][0]:
                restore(log['best'][1])
            before = log['best'][0]
            t_ = clock()
            cong = cugr_detour.congestion_view(G)
            bn_all = bad_nets()
            hb = _hash(bn_all.astype(np.int64), 77 + dr + 1000 * seed) % db
            n_sh = n_tr = 0
            for b in range(db):
                bn = bn_all[hb == b]
                if not len(bn):
                    continue
                nodes = net_nodes(bn)
                rip(bn)
                G.costs()
                new, (ntr, nsh) = cugr_detour.detour_trees(G, T, sol, nodes, cong, pin_info, detour_ratio,
                                                           detour_count)
                n_tr += ntr
                if len(new['x']):
                    replace_trees(new)
                    n_sh += len(new['nets'])
                route(bn, 1, zk)
            tm['detour'] += clock() - t_
            log['detour'].append((len(bn_all), n_tr, n_sh))
            if verbose:
                print('  cugr: detour round %d: %d nets, %d congested trunks, %d nets shifted'
                      % (dr, len(bn_all), n_tr, n_sh))
            if not n_sh:
                break
            negotiate(detour_iterations)
            o3 = G.overflow()[0]
            log['detour_best'].append(int(min(log['best'][0], o3)))
            if min(log['best'][0], o3) >= before:
                break
    log['maze_best'].append(int(min(log['best'][0], G.overflow()[0])))
    t_maze = t_low = clock()                          # (the maze's start; the time of the last new lowest overflow)
    for mr in range(maze_rounds):
        t_mr = clock()
        if maze_time is not None and t_mr - t_maze > maze_time:
            break
        o3 = G.overflow()[0]
        if o3 <= 0:
            break
        keep_best(o3)
        if maze_from_best and o3 > log['best'][0]:
            restore(log['best'][1])                   # (a maze round that made things worse: start from the best)
        # the nets still over an overflowing edge: a new tree by maze routing (2D, with bend costs) on the present
        # costs, then the layer DP on it, then more negotiation
        bn_all = bad_nets()
        bn_all = bn_all[np.argsort(hpwl[bn_all], kind='stable')]
        hb = _hash(bn_all.astype(np.int64), 31 + mr + 1000 * seed) % max(1, maze_batches)
        n_mazed = 0
        for b in range(max(1, maze_batches)):
            # in hashed batches, each against the routes of the batches before it (less herding)
            if maze_time is not None and b and clock() - t_maze > maze_time:
                if verbose:
                    print('  cugr: maze time (%gs) spent' % maze_time)
                break
            bn = bn_all[hb == b]
            if not len(bn):
                continue
            rip(bn)
            G.costs()
            t_ = clock()
            new = _maze_trees(G, T, bn, maze_margin * maze_grow ** mr, via_cost, L, max_states=maze_states,
                               workers=maze_workers)
            t1_ = time.time(); tm['maze'] += t1_ - t_
            n_mazed += len(new['nets'])
            if len(new['x']):
                replace_trees(new)
                route(new['nets'], 1, 0)
            rest = np.setdiff1d(bn, new['nets'])                 # nets the maze left alone: back as they were
            if len(rest):
                route(rest, 1, zk)
            tm['maze_layers'] += clock() - t1_
        log['mazed'].append(n_mazed)
        if not n_mazed:                                 # (no net got a new tree: the state is as it was; more rounds
            break                                       # would repeat it)
        negotiate(maze_iterations)
        log['maze_best'].append(int(min(log['best'][0], G.overflow()[0])))
        log['maze_sec'].append(round(clock() - t_mr, 2))
        mb = log['maze_best']
        t_end = clock()
        if mb[-1] < min(mb[:-1]):
            t_low = t_end
        elif maze_slack and t_end - t_low > maze_slack * (t_low - t0):
            if verbose:
                print('  cugr: maze rounds since the last new lowest overflow took %.0fs (> %g x %.0fs): no more'
                      % (t_end - t_low, maze_slack, t_low - t0))
            break
        if maze_time is not None and t_end - t_maze > maze_time:
            if verbose:
                print('  cugr: maze time (%gs) spent' % maze_time)
            break
        if maze_patience and mr + 1 >= maze_patience and mb[-1] >= mb[0]:
            if verbose:
                print('  cugr: %d maze rounds, none below the overflow before them: no more' % (mr + 1))
            break
        if maze_stall and len(mb) > maze_stall and mb[-1] >= mb[-1 - maze_stall]:
            if verbose:
                print('  cugr: %d maze rounds without a new lowest overflow: no more' % maze_stall)
            break
    o3 = G.overflow()[0]
    if o3 > log['best'][0]:
        restore(log['best'][1])                       # the lowest overflow seen
        if verbose:
            print('  cugr: overflow 3D %d at the end: back to the lowest, %d' % (o3, log['best'][0]))
    log['best'] = None
    it = log['it']
    ripped = log['ripped']
    all_idx = alive_idx()
    N = int(len(all_idx))
    o3, o2, _ = G.overflow()
    if bool(G.no_route):
        raise RuntimeError('cugr: a net has no finite-cost route (no routing layer of a direction?)')
    if dev.type == 'cuda':
        torch.cuda.synchronize(dev)
    t_la = time.time() - t0
    # routes: legs and via stacks
    legs, bends, idx = _legs(T, sol, all_idx, dev)
    pl_net, pl = [], []
    netv = torch.as_tensor(T['net'], device=dev)
    for hz, line, a, b, lay, ii in legs:
        m = a != b
        hz, line, a, b, lay, ii = hz[m], line[m], a[m], b[m], lay[m], ii[m]
        x0 = torch.where(hz, a, line); y0 = torch.where(hz, line, a)
        x1 = torch.where(hz, b, line); y1 = torch.where(hz, line, b)
        pl.append(torch.stack([x0, y0, lay + 1, x1, y1, lay + 1], 1)); pl_net.append(netv[ii])
    # vias: (net, x, y, lo, hi) spans at nodes and bends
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
                                 source='attar.naive.global_route')
    routed |= np.isin(np.arange(E), nets)
    if dev.type == 'cuda':
        torch.cuda.synchronize(dev)
    stats = {'wirelength_um': rt.wirelength(tile), 'vias': rt.vias(), 'branches': len(e),
             'nets_routed': int(routed.sum()), 'overflow_initial': ov0, 'overflow_2d': o2, 'overflow_3d': o3,
             'iterations': it, 'la_rounds': 0, 'seconds': time.time() - t0, 'seconds_capacity': t_cap,
             'seconds_tree': t_tree - t_cap, 'seconds_2d': t_2d - t_tree, 'seconds_layers': t_la - t_2d,
             'tile': tile, 'grid': (nx, ny), 'incremental': False, 'nets_rerouted': int((deg >= 2).sum()),
             'trees_flute': n_flute, 'engine': 'cugr', 'nets_ripped': ripped, 'nets_mazed': log['mazed'],
             'maze_best': log['maze_best'], 'maze_seconds': log['maze_sec'],
             'tree_nodes': N, 'seconds_rrr': tm['rrr'], 'seconds_maze': tm['maze'],
             'seconds_maze_layers': tm['maze_layers'], 'seconds_routes': time.time() - t0 - t_la,
             'seconds_detour': tm['detour'], 'detour': log['detour'], 'detour_best': log['detour_best']}
    if verbose:
        print('  cugr: %d nets, %d tree nodes, WL %d um, %d vias, overflow 2D %d / 3D %d, %.2fs'
              % (stats['nets_routed'], N, stats['wirelength_um'], stats['vias'], o2, o3, stats['seconds']))
    return rt, stats

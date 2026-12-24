"""A global router on OpenROAD's gcell grid and edge capacities (attar.eval.rules.routing.capacity), in PyTorch (any device).

1. Pins (pins_from_ir): OpenROAD's (GlobalRouter without access points; groutes.pins_from_ir_shapes, from the routing
   fact's pin shapes and the frame DEF's IO pins): on-grid position the most common gcell of the connection-layer
   shapes' middles (moved to a single track the pin overlaps), connection layer the highest shape layer in the range,
   position the lower-left of the last shape. Checked equal to OpenROAD's write_pin_locations on 14 ORFS designs. IRs
   without pin shapes: the gcell of the pin's center and its LEF layer.
2. Topology: per net, the tree OpenROAD's router builds (FastRoute -> stt::SteinerTreeBuilder -> pdr::primDijkstra,
   alpha 0.3, steinerized; attar.eval.timing.steiner_big) over its pins as findFastRoutePins passes them (instance pins
   then IO pins, deduplicated by gcell and layer, rooted at the driver, unsorted); each non-zero tree edge is a branch.
   The same trees as stt::report_pd_tree on that input (orfs_runs/tree_check). Not modeled: the FLUTE fallback when
   checkTree rejects a tree (not seen on the designs checked), nets with a routing alpha of 0.
3. 2D routing (as gsta's ggr): every branch an L, then negotiated rip-up and reroute: branches over an overflowing edge,
   in hashed batches, take the cheapest Z / L pattern (HVH with any middle column, VHV with any middle row, up to
   `margin` gcells beyond their box); an edge costs 1 + history + pres x (excess with one more wire); history grows on
   overflowing edges each iteration, pres by pres_grow.
4. Layer assignment: every straight piece cut into chunks of at most la_chunk gcells, each chunk on one layer of its
   direction in the routing range, shortest pieces first in batches: the lowest layer with room along all of the
   chunk, else the one it overflows least (+ step per layer up); then rounds of rip-up and reassignment of the chunks
   over a full edge; consecutive chunks of a piece on one layer are merged back into one segment.
5. Routes: per piece a planar segment between gcell centers; at every tree point a via stack over the layers of the
   pieces and pins there; a net within one gcell: a stack from its pins' layers to the lowest routing layer.
Steps 1-2 are OpenROAD's; steps 3-5 are not a port of FastRoute (no maze stage, no 3D layer-assignment DP): their
numbers are checked against OpenROAD's (tools/validate_router.py), not claimed equal.
"""
import json
import os
import time

import numpy as np
import torch

from ... import _d2h
from ...orient import abcd, place_rects
from .groutes import GlobalRoutes

GRT_ALPHA = 0.3       # stt::SteinerTreeBuilder's default alpha_ (ORFS sets no routing alpha)


def pins_from_ir(d, g, lo, hi, pos=None):
    """Per pin: pt (P, 2) dbu, grid (P, 2) gcell index, layer (P,) routing level (at most hi), from the IR: grt's pin
    model (groutes.pins_from_ir_shapes: the pin's shapes, OpenROAD's on-grid position and connection layer) where the
    routing fact has the pins' shapes; otherwise (older IRs, pins without shapes) the pin's center and its LEF layer."""
    from .groutes import pins_from_ir_shapes
    pt_s, gp_s, la_s, ok = pins_from_ir_shapes(d, g, hi, pos)
    if ok.all():
        pt, gp, layer = pt_s, gp_s, np.minimum(la_s, hi)
    else:
        pt, gp, layer = _pins_from_ir_center(d, g, lo, hi, pos)
        pt[ok] = pt_s[ok]; gp[ok] = gp_s[ok]; layer[ok] = np.minimum(la_s[ok], hi)
    # a pin outside the grid (off the die: an illegal placement) goes to the nearest gcell; grt leaves it unrouted
    gp[:, 0] = np.clip(gp[:, 0], 0, g['nx'] - 1); gp[:, 1] = np.clip(gp[:, 1], 0, g['ny'] - 1)
    return pt, gp, layer


def _pins_from_ir_center(d, g, lo, hi, pos=None):
    """pins_from_ir without pin shapes: the gcell of the pin's center, its LEF layer, the lower-left of its LEF box.
    For IRs distilled before the routing fact had rm_pin, and for pins the shapes do not cover (masters a resize or a
    netlist edit added, IO pins an edit added)."""
    a, n = d.raw, d.names
    dbu = d.dbu
    P = len(a['p_cell'])
    pp = _d2h.numpy(d.pin_pos(pos).detach().double())
    ctr = np.rint(pp * dbu).astype(np.int64)
    x0, y0 = g['die'][0], g['die'][1]
    tile, nx, ny = g['tile'], g['nx'], g['ny']
    gx = np.clip((ctr[:, 0] - x0) // tile, 0, nx - 1); gy = np.clip((ctr[:, 1] - y0) // tile, 0, ny - 1)
    mp = a['p_mpin'].astype(np.int64)
    cell = a['p_cell'].astype(np.int64)
    layer = np.full(P, lo, np.int64)
    cp = mp >= 0
    if 'm_pin_layer' in a:
        ml = a['m_pin_layer'].astype(np.int64)[mp[cp]]
        layer[cp] = np.where(ml >= 0, ml + 1, 1)
    # IO pins: their DEF layer
    io = np.nonzero(~cp)[0]
    if len(io):
        tj = os.path.join(d.path, 'timing.json')
        iol = {}
        if os.path.exists(tj):
            with open(tj) as f:
                iol = json.load(f).get('io_layer') or {}
        lid = {nm: i + 1 for i, nm in enumerate(n['layers'])}
        from ...io.export import pin_layers
        h, v = pin_layers(d)
        die = g['die']
        for p in io.tolist():
            nm = iol.get(str(int(cell[p])))
            if nm in lid:
                layer[p] = lid[nm]
            else:
                x, y = ctr[p]
                side = int(np.argmin([y - die[1], die[2] - x, die[3] - y, x - die[0]]))
                layer[p] = lid[v if side in (0, 2) else h]
    layer = np.minimum(layer, hi)
    # pt: the lower-left of the pin's LEF box at the placement
    pt = ctr.copy()
    if cp.any():
        P_ = (d.pos if pos is None else pos)
        cpos = np.rint(_d2h.numpy(P_.detach().double()) * dbu).astype(np.int64)
        msz = a['m_size'].astype(np.int64); cm = a['c_master'].astype(np.int64)
        c = cell[cp]; mi = cm[c]
        A, B, C, D = abcd(d.orient.cpu().numpy()[c])
        x0, y0, _, _ = place_rects(A, B, C, D, msz[mi, 0], msz[mi, 1], cpos[c, 0], cpos[c, 1],
                                   a['m_pin_box'].astype(np.int64)[mp[cp]])
        pt[cp, 0] = x0; pt[cp, 1] = y0
    return pt, np.stack([gx, gy], 1), layer


def _pieces(seg, typ, mid):
    """The (up to) three straight pieces of each routed branch: (branch, dir 0 h / 1 v, line, a, b) with a < b."""
    ax, ay, bx, by = seg.unbind(1)
    m = mid
    t0 = typ == 0
    # type 0 (HVH): h on ay from ax to m, v on m from ay to by, h on by from m to bx
    # type 1 (VHV): v on ax from ay to m, h on m from ax to bx, v on bx from m to by
    d1 = torch.where(t0, 0, 1); l1 = torch.where(t0, ay, ax); a1 = torch.where(t0, ax, ay); b1 = m
    d2 = torch.where(t0, 1, 0); l2 = m; a2 = torch.where(t0, ay, ax); b2 = torch.where(t0, by, bx)
    d3 = torch.where(t0, 0, 1); l3 = torch.where(t0, by, bx); a3 = m; b3 = torch.where(t0, bx, by)
    br = torch.arange(len(seg), device=seg.device)
    P = torch.stack([torch.cat([br, br, br]), torch.cat([d1, d2, d3]), torch.cat([l1, l2, l3]),
                     torch.cat([a1, a2, a3]), torch.cat([b1, b2, b3])], 1)
    lo_, hi_ = torch.minimum(P[:, 3], P[:, 4]), torch.maximum(P[:, 3], P[:, 4])
    P[:, 3], P[:, 4] = lo_, hi_
    return P[lo_ < hi_]


class _Grid2D:
    """2D usage, history and cost prefix sums: horizontal edges per row [ny][nx - 1], vertical per column [nx][ny - 1]."""

    def __init__(self, ch, cv, dev):
        self.ch, self.cv = ch.to(dev).float(), cv.to(dev).float()
        self.ny, self.nx = ch.shape[0], ch.shape[1] + 1
        self.hh = torch.zeros_like(self.ch); self.hv = torch.zeros_like(self.cv)
        self.dev = dev

    def usage(self, pieces):
        nx, ny, dev = self.nx, self.ny, self.dev
        uh = torch.zeros(ny * (nx + 1), device=dev); uv = torch.zeros(nx * (ny + 1), device=dev)
        for dirv, u, L in ((0, uh, nx + 1), (1, uv, ny + 1)):
            q = pieces[pieces[:, 1] == dirv]
            one = torch.ones(len(q), device=dev)
            u.index_add_(0, q[:, 2] * L + q[:, 3], one); u.index_add_(0, q[:, 2] * L + q[:, 4], -one)
        self.uh = uh.view(ny, nx + 1).cumsum(1)[:, :nx - 1]
        self.uv = uv.view(nx, ny + 1).cumsum(1)[:, :ny - 1]

    def add(self, pieces, sign):
        """Add (sign 1) or remove (-1) pieces' usage (counts: exact in float32)."""
        nx, ny, dev = self.nx, self.ny, self.dev
        for dirv, L, n in ((0, nx + 1, ny), (1, ny + 1, nx)):
            q = pieces[pieces[:, 1] == dirv]
            if not len(q):
                continue
            dd = torch.zeros(n * L, device=dev)
            one = torch.full((len(q),), float(sign), device=dev)
            dd.index_add_(0, q[:, 2] * L + q[:, 3], one); dd.index_add_(0, q[:, 2] * L + q[:, 4], -one)
            if dirv == 0:
                self.uh += dd.view(ny, nx + 1).cumsum(1)[:, :nx - 1]
            else:
                self.uv += dd.view(nx, ny + 1).cumsum(1)[:, :ny - 1]

    def overflow(self):
        oh = (self.uh - self.ch).clamp(min=0); ov = (self.uv - self.cv).clamp(min=0)
        return float(torch.ceil(oh).sum() + torch.ceil(ov).sum()), float(max(oh.max(), ov.max()))

    def costs(self, pres, hist=0.0):
        if hist:
            self.hh += hist * (self.uh > self.ch); self.hv += hist * (self.uv > self.cv)
        z = lambda n: torch.zeros(n, 1, device=self.dev)  # noqa: E731
        c_h = 1 + self.hh + pres * (self.uh + 1 - self.ch).clamp(min=0)
        c_v = 1 + self.hv + pres * (self.uv + 1 - self.cv).clamp(min=0)
        self.PH = torch.cat([z(self.ny), c_h.cumsum(1)], 1)
        self.PV = torch.cat([z(self.nx), c_v.cumsum(1)], 1)
        self.OH = torch.cat([z(self.ny), (self.uh > self.ch).float().cumsum(1)], 1)
        self.OV = torch.cat([z(self.nx), (self.uv > self.cv).float().cumsum(1)], 1)

    @staticmethod
    def _span(Pf, line, a, b, L):
        lo, hi = torch.minimum(a, b), torch.maximum(a, b)
        return Pf[line * L + hi] - Pf[line * L + lo]

    def h(self, y, a, b, over=False):
        return self._span((self.OH if over else self.PH).view(-1), y, a, b, self.nx)

    def v(self, x, a, b, over=False):
        return self._span((self.OV if over else self.PV).view(-1), x, a, b, self.ny)

    def path(self, seg, typ, mid, over=False, via=0.0):
        ax, ay, bx, by = seg.unbind(1)
        # mid is a column for type 0 and a row for type 1; both costs are computed and one is kept, so each formula
        # clamps mid into its own axis (the discarded one would otherwise index past the grid when nx != ny)
        m0, m1 = mid.clamp(max=self.nx - 1), mid.clamp(max=self.ny - 1)
        c0 = self.h(ay, ax, m0, over) + self.v(m0, ay, by, over) + self.h(by, m0, bx, over)
        c1 = self.v(ax, ay, m1, over) + self.h(m1, ax, bx, over) + self.v(bx, m1, by, over)
        if via:
            c0 = c0 + via * (ay != by) * ((m0 != ax).float() + (m0 != bx).float())
            c1 = c1 + via * (ax != bx) * ((m1 != ay).float() + (m1 != by).float())
        return torch.where(typ == 0, c0, c1)

    def best(self, seg, margin, via, chunk=1 << 22):
        """The cheapest pattern of each branch: (type, mid)."""
        nB = len(seg)
        dev = self.dev
        typ = torch.zeros(nB, dtype=torch.long, device=dev); mid = seg[:, 2].clone()
        best = torch.full((nB,), float('inf'), device=dev)
        for t, (i0, i1, n) in ((0, (0, 2, self.nx)), (1, (1, 3, self.ny))):
            lo = (torch.minimum(seg[:, i0], seg[:, i1]) - margin).clamp(min=0)
            hi = (torch.maximum(seg[:, i0], seg[:, i1]) + margin).clamp(max=n - 1)
            w = hi - lo + 1
            order = torch.argsort(w)
            W_sorted = w[order]
            start = 0
            Wh = W_sorted.cpu().numpy()
            while start < nB:
                end = min(nB, start + max(1, chunk // max(1, int(Wh[start]))))
                W = int(Wh[end - 1])
                k = max(1, min(end - start, chunk // max(1, W)))
                W = int(Wh[start + k - 1])
                idx = order[start:start + k]
                mm = lo[idx, None] + torch.arange(W, device=dev)[None]
                ok = mm <= hi[idx, None]
                mm = torch.minimum(mm, hi[idx, None])
                s = seg[idx, None, :].expand(-1, W, -1).reshape(-1, 4)
                c = self.path(s, torch.full((len(s),), t, device=dev), mm.reshape(-1), via=via).view(k, W)
                c = torch.where(ok, c, torch.full_like(c, float('inf')))
                cb, j = c.min(1)
                better = cb < best[idx]
                best[idx] = torch.where(better, cb, best[idx])
                typ[idx] = torch.where(better, torch.full_like(j, t), typ[idx])
                mid[idx] = torch.where(better, mm[torch.arange(k, device=dev), j], mid[idx])
                start += k
        return typ, mid


def _hash(i, it):
    x = (i * 2654435761 + it * 97) & 0xFFFFFFFF
    x ^= x >> 16; x = (x * 0x7feb352d) & 0xFFFFFFFF; x ^= x >> 15; x = (x * 0x846ca68b) & 0xFFFFFFFF; x ^= x >> 16
    return x


class _Layers:
    """Layer assignment state: per routing layer its capacity and usage ([ny][nx - 1] horizontal, [nx][ny - 1]
    vertical), and the layers of each direction bottom up."""

    def __init__(self, h3, v3, lo0, hi0, horiz, dev, la_step):
        self.caps, self.use, self.dev, self.la_step = {}, {}, dev, la_step
        for l in range(lo0, hi0 + 1):
            if horiz[l]:
                self.caps[l] = torch.as_tensor(h3[l], dtype=torch.float32, device=dev)                # [ny][nx - 1]
            else:
                self.caps[l] = torch.as_tensor(v3[l].T.copy(), dtype=torch.float32, device=dev)       # [nx][ny - 1]
            self.use[l] = torch.zeros_like(self.caps[l])
        self.lay_d = {0: [l for l in range(lo0, hi0 + 1) if horiz[l]], 1: [l for l in range(lo0, hi0 + 1) if not horiz[l]]}

    @staticmethod
    def span(prefix, q, Lw):
        return prefix[q[:, 2] * Lw + q[:, 4]] - prefix[q[:, 2] * Lw + q[:, 3]]

    def add(self, P, Pl, sel, sign):
        """Add (sign 1) or remove (-1) the usage of chunks sel on their layers."""
        q = P[sel]; ls = Pl[sel]
        for l in self.use:
            m_ = ls == l
            if not bool(m_.any()):
                continue
            qm = q[m_]
            c = self.caps[l]; Lw = c.shape[1] + 1
            dd = torch.zeros(c.shape[0] * Lw, device=self.dev)
            one = torch.full((len(qm),), float(sign), device=self.dev)
            dd.index_add_(0, qm[:, 2] * Lw + qm[:, 3], one); dd.index_add_(0, qm[:, 2] * Lw + qm[:, 4], -one)
            self.use[l] += dd.view(c.shape[0], Lw).cumsum(1)[:, :-1]

    def assign(self, P, Pl, sel):
        """Each chunk of sel on the lowest layer of its direction with room along all of it, else the one it
        overflows least (+ la_step per layer up), against the present usage; then its usage added."""
        q = P[sel]
        dev = self.dev
        for dirv in (0, 1):
            s2 = torch.nonzero(q[:, 1] == dirv).flatten()
            if not len(s2) or not self.lay_d[dirv]:
                continue
            qq = q[s2]
            full_l, cost_l = [], []
            for k, l in enumerate(self.lay_d[dirv]):
                c, u = self.caps[l], self.use[l]
                Lw = c.shape[1] + 1
                z = torch.zeros(c.shape[0], 1, device=dev)
                e1 = u + 1 - c
                full_l.append(self.span(torch.cat([z, (e1 > 0).float().cumsum(1)], 1).view(-1), qq, Lw))
                cost_l.append(self.span(torch.cat([z, e1.clamp(min=0).cumsum(1)], 1).view(-1), qq, Lw) + self.la_step * k)
            F = torch.stack(full_l, 1); Cc = torch.stack(cost_l, 1)
            free = F == 0
            pick = torch.where(free.any(1), free.float().argmax(1), Cc.argmin(1))
            Pl[sel[s2]] = torch.as_tensor(self.lay_d[dirv], device=dev)[pick]
        self.add(P, Pl, sel, 1)

    def overflowing(self, P, Pl, sel=None):
        """Per chunk (of sel, default all): does it cross an edge of its layer used beyond capacity."""
        if sel is not None:
            P, Pl = P[sel], Pl[sel]
        out = torch.zeros(len(P), dtype=torch.bool, device=self.dev)
        for l in self.use:
            m_ = torch.nonzero(Pl == l).flatten()
            if not len(m_):
                continue
            c = self.caps[l]; Lw = c.shape[1] + 1
            z = torch.zeros(c.shape[0], 1, device=self.dev)
            po = torch.cat([z, (self.use[l] > c).float().cumsum(1)], 1).view(-1)
            out[m_] = self.span(po, P[m_], Lw) > 0
        return out

    def overflow(self):
        return sum(float(torch.ceil((self.use[l] - self.caps[l]).clamp(min=0)).sum()) for l in self.use)


def _chunks(P0, la_chunk, dev):
    """Pieces cut into chunks of at most la_chunk gcells: (chunks, the piece of each chunk)."""
    plen0 = P0[:, 4] - P0[:, 3]
    nch = (plen0 + la_chunk - 1) // la_chunk
    pid = torch.repeat_interleave(torch.arange(len(P0), device=dev), nch)
    cix = torch.arange(len(pid), device=dev) - torch.repeat_interleave(torch.cumsum(nch, 0) - nch, nch)
    P = P0[pid].clone()
    P[:, 3] = P0[pid, 3] + cix * la_chunk
    P[:, 4] = torch.minimum(P[:, 3] + la_chunk, P0[pid, 4])
    return P, pid, plen0


def _net_branches(gp, p_net, deg, E, nx, ny, nets=None, play=None, iterm=None, drv=None, check=False, alpha=GRT_ALPHA,
                  palpha=None):
    """Per net with pins in two or more gcells, the Steiner tree OpenROAD's global router builds (FastRoute ->
    stt::SteinerTreeBuilder: pdr::primDijkstra, alpha 0.3) over its pins as GlobalRouter::findFastRoutePins passes them:
    instance pins in net order then IO pins (makeItermPins, makeBtermPins), deduplicated by (gcell, connection layer),
    rooted at the last driver kept; points in that order, unsorted (the tree's ties follow it). Its non-zero edges, left
    end first (B, 4), and their nets. play / iterm / drv: per pin its connection layer, instance pin (vs IO pin) and
    grt driver (Pin::isDriver); without them, distinct gcells in pin order rooted at the first. nets: a mask (E,) to
    build only those (a net's tree depends on its own pins only). check: also return the number of trees stt's
    checkTree rejects (OpenROAD builds those with FLUTE; Attar keeps the Prim-Dijkstra tree). alpha: Prim-Dijkstra's
    (grt's 0.3 by default; 0: Prim's minimum spanning tree, steinerized). palpha (P,): per pin an alpha instead (a
    point's: the largest of its pins'), as steiner_big.pd_edges'."""
    from ..timing import steiner_big
    P = len(gp)
    ok = deg[p_net] >= 2
    if nets is not None:
        ok = ok & nets[p_net]
    lay = np.zeros(P, np.int64) if play is None else np.asarray(play, np.int64)
    L = int(lay.max()) + 1
    key = (p_net * (nx * ny) + gp[:, 1] * nx + gp[:, 0]) * L + lay
    idx = np.nonzero(ok)[0]
    io = np.zeros(P, bool) if iterm is None else ~np.asarray(iterm, bool)
    o = np.lexsort((idx, io[idx], p_net[idx]))                  # per net: instance pins, then IO pins
    idx = idx[o]
    k = key[idx]
    # first occurrence of each (net, gcell, layer) in that order
    _, first, inv = np.unique(k, return_index=True, return_inverse=True)
    keep = np.zeros(len(idx), bool); keep[first] = True
    src = idx[keep]
    pa = None
    if palpha is not None:                                      # per point the largest of its pins' alphas
        at = np.searchsorted(np.sort(first), first)             # each key's point (src is in first-occurrence order)
        pa = np.zeros(len(src), np.float64)
        np.maximum.at(pa, at[inv.ravel()], np.asarray(palpha, np.float64)[idx])
    pn = p_net[src]
    # nets with every point in one gcell have no edge (zero-length only): leave them out
    cnt = np.bincount(pn, minlength=E)
    ptr = np.concatenate([[0], np.cumsum(cnt)])
    root = np.zeros(E, np.int64)
    if drv is not None:
        dv = np.asarray(drv, bool)[src]
        rank = np.arange(len(src)) - ptr[pn]
        has = np.zeros(E, bool); has[pn[dv]] = True
        last = np.zeros(E, np.int64)
        np.maximum.at(last, pn[dv], rank[dv])                   # the last driver kept
        root = np.where(has, last, 0)
    r = steiner_big.pd_edges(gp[src, 0], gp[src, 1], ptr, alpha=alpha, drv=root, sort=False, check=check, palpha=pa)
    e = r[0].astype(np.int64)
    sw = (e[:, 0] > e[:, 2]) | ((e[:, 0] == e[:, 2]) & (e[:, 1] > e[:, 3]))
    e[sw] = e[sw][:, [2, 3, 0, 1]]
    if check:
        return e, np.asarray(r[1], np.int64), int(r[2].sum())
    return e, np.asarray(r[1], np.int64)


def grt_pin_roles(d):
    """Per pin: (instance pin (vs IO pin), grt driver (Pin::isDriver: an INPUT IO pin, an OUTPUT / INOUT instance
    pin))."""
    from ...io.distill import D_INOUT, D_OUT
    a = d.raw
    iterm = a['p_mpin'] >= 0
    pdir = _d2h.numpy(d.pin_dir)
    drv = np.where(iterm, (pdir == D_OUT) | (pdir == D_INOUT), pdir == D_OUT)
    return iterm, drv


def _assemble(d, P, Pl, pid, enet, pt, gp, play, p_net, ok, E, g, lo, changed=None, prev=None):
    """Routes from the chunks and their layers: consecutive chunks of a piece on one layer merged into a planar
    segment, a via stack at every point where pieces end or pins are, gcell indices to dbu. changed / prev: P holds
    the chunks of the changed nets only; every other net keeps its segments of the routes prev, in their order."""
    dev = P.device
    if changed is not None:
        ok = ok & changed[p_net]
    new = torch.ones(len(P), dtype=torch.bool, device=dev)
    new[1:] = (pid[1:] != pid[:-1]) | (Pl[1:] != Pl[:-1])
    run = torch.cumsum(new.long(), 0) - 1
    first = torch.nonzero(new).flatten()
    R_ = P[first].clone()
    R_[:, 4] = torch.zeros(len(first), dtype=torch.long, device=dev).scatter_reduce(0, run, P[:, 4], 'amax',
                                                                                     include_self=False)
    P, Pl = R_, Pl[first]
    # 3D segments (gcell indices, routing levels), then dbu
    Pn = _d2h.numpy(P); Ln = _d2h.numpy(Pl) + 1
    br_net = enet[Pn[:, 0]]
    hz = Pn[:, 1] == 0
    sx0 = np.where(hz, Pn[:, 3], Pn[:, 2]); sy0 = np.where(hz, Pn[:, 2], Pn[:, 3])
    sx1 = np.where(hz, Pn[:, 4], Pn[:, 2]); sy1 = np.where(hz, Pn[:, 2], Pn[:, 4])
    planar = np.stack([sx0, sy0, Ln, sx1, sy1, Ln], 1)
    return _routes_from_3d(d, br_net, planar, pt, gp, play, p_net, ok, E, g, lo, changed=changed, prev=prev)


def _routes_from_3d(d, br_net, planar, pt, gp, play, p_net, ok, E, g, lo, vias=None, changed=None, prev=None,
                    source='attar.route.global_route'):
    """GlobalRoutes from planar 3D segments in gcell / level coordinates: planar (S, 6) (x0, y0, l, x1, y1, l) of nets
    br_net (S,). Vias: without `vias`, at every (net, gcell) where segments end or pins are, one stack over the layers
    there (min to max); vias (V, 4) (net, x, y, level): explicit unit vias from level to level + 1 (duplicates merged),
    plus the stacks of nets within one gcell. Either way a net within one gcell gets a stack from its pins' layers to
    the lowest routing level lo. ok: the pins of routed nets (multi-pin). changed / prev: planar holds the changed nets
    only; every other net keeps its segments of the routes prev. Segments grouped by net, stable within a net.
    Returns (GlobalRoutes, routed (E,) bool)."""
    tile, nx, ny = g['tile'], g['nx'], g['ny']
    X0, Y0 = g['die'][0], g['die'][1]
    sx0, sy0, Ln, sx1, sy1 = planar[:, 0], planar[:, 1], planar[:, 2], planar[:, 3], planar[:, 4]
    routed = np.zeros(E, bool); routed[br_net] = True
    loc = ok & ~routed[p_net]                          # a net within one gcell: its pins up to the lowest routing layer
    if vias is None:
        # via stacks at every point where pieces end or pins are: per (net, gx, gy) the layer span
        ev_net = np.concatenate([br_net, br_net, p_net[ok]])
        ev_x = np.concatenate([sx0, sx1, gp[ok, 0]]); ev_y = np.concatenate([sy0, sy1, gp[ok, 1]])
        ev_l = np.concatenate([Ln, Ln, play[ok]])
    else:
        ev_net, ev_x, ev_y, ev_l = (np.zeros(0, np.int64),) * 4
    ev_net = np.concatenate([ev_net, p_net[loc]]); ev_x = np.concatenate([ev_x, gp[loc, 0]])
    ev_y = np.concatenate([ev_y, gp[loc, 1]]); ev_l = np.concatenate([ev_l, np.full(int(loc.sum()), lo)])
    if vias is not None:                               # the single-gcell nets' pins join their stacks
        ev_net = np.concatenate([ev_net, p_net[loc]]); ev_x = np.concatenate([ev_x, gp[loc, 0]])
        ev_y = np.concatenate([ev_y, gp[loc, 1]]); ev_l = np.concatenate([ev_l, play[loc]])
    k3 = (ev_net * nx + ev_x) * ny + ev_y
    uk3, inv = np.unique(k3, return_inverse=True)
    lmin = np.full(len(uk3), 10 ** 9); lmax = np.full(len(uk3), -1)
    np.minimum.at(lmin, inv, ev_l); np.maximum.at(lmax, inv, ev_l)
    vn = uk3 // (nx * ny); vx = (uk3 // ny) % nx; vy = uk3 % ny
    nv = np.maximum(lmax - lmin, 0)                    # vias in each stack
    rep = np.repeat(np.arange(len(uk3)), nv)
    step = np.arange(len(rep)) - np.repeat(np.cumsum(nv) - nv, nv)
    l0 = lmin[rep] + step
    vias_s = np.stack([vx[rep], vy[rep], l0, vx[rep], vy[rep], l0 + 1], 1)
    vnet = vn[rep]
    if vias is not None and len(vias):
        vias = np.asarray(vias, np.int64)
        u = np.sort(((vias[:, 0] * nx + vias[:, 1]) * ny + vias[:, 2]) * 64 + vias[:, 3])
        u = u[np.r_[True, u[1:] != u[:-1]]] if len(u) else u   # (np.unique, without its slower hashing)
        un, ux, uy, ul = u // (64 * nx * ny), (u // (64 * ny)) % nx, (u // 64) % ny, u % 64
        vias_s = np.concatenate([vias_s, np.stack([ux, uy, ul, ux, uy, ul + 1], 1)])
        vnet = np.concatenate([vnet, un])
    segs = np.concatenate([planar, vias_s])
    snet = np.concatenate([br_net, vnet])
    o = np.argsort(snet, kind='stable')
    segs, snet = segs[o], snet[o]
    dbu_xy = lambda v, o_: v * tile + tile // 2 + o_  # noqa: E731
    out = segs.copy()
    out[:, 0] = dbu_xy(segs[:, 0], X0); out[:, 3] = dbu_xy(segs[:, 3], X0)
    out[:, 1] = dbu_xy(segs[:, 1], Y0); out[:, 4] = dbu_xy(segs[:, 4], Y0)
    if changed is not None:                             # the other nets' segments as they were
        kp = ~changed[prev.seg_net]
        snet = np.concatenate([prev.seg_net[kp], snet]); out = np.concatenate([prev.seg[kp], out])
        o = np.argsort(snet, kind='stable')
        snet, out = snet[o], out[o]
        routed = routed | (prev.routed() & ~changed)
    gxy = np.stack([dbu_xy(gp[:, 0], X0), dbu_xy(gp[:, 1], Y0)], 1)
    rt = GlobalRoutes(d, snet, out, pin_pt=pt, pin_grid=gxy, pin_layer=play, min_layer=lo, source=source)
    return rt, routed


def _grid2d(h3, v3, lo0, hi0, dev):
    """The 2D grid of the routing range: per direction the capacities summed over its layers."""
    ch = torch.as_tensor(h3[lo0:hi0 + 1].sum(0), dtype=torch.float32)              # [ny][nx - 1]
    cv = torch.as_tensor(v3[lo0:hi0 + 1].sum(0).T.copy(), dtype=torch.float32)     # [nx][ny - 1]
    return _Grid2D(ch, cv, dev)


def _assign_layers(LA, P, Pl, order, la_batches, la_iterations, first=0):
    """Layer assignment of the chunks P[first:] (the others keep their layers): in la_batches batches of `order`
    (their indices, shortest pieces first), then rounds of rip-up and reassignment of those over a full edge, in 8
    hashed batches. Returns the number of rounds."""
    n = len(order)
    nb = max(1, min(la_batches, n))
    for bi in range(nb):
        sel = order[bi * n // nb:(bi + 1) * n // nb]
        if len(sel):
            LA.assign(P, Pl, sel)
    mov = torch.arange(first, len(P), device=P.device)
    hp = torch.as_tensor(_hash(np.arange(first, len(P), dtype=np.int64), 7) % 8, device=P.device)
    la_rounds = 0
    for la_rounds in range(la_iterations):
        ov = LA.overflowing(P, Pl, mov)
        if not bool(ov.any()):
            break
        for b in range(8):                              # rip up and reassign in hashed batches
            sel = mov[ov & (hp == (b + la_rounds) % 8)]
            if len(sel):
                LA.add(P, Pl, sel, -1)
                LA.assign(P, Pl, sel)
    return la_rounds


def _finish(rt, routed, state, dev, t0, times, B, ov, it, la_rounds, g, incremental, rerouted, n_flute):
    """Keep the router's state on the routes (global_route(previous=...)) and make the stats. times: (capacity, tree,
    2D, layers) end times since t0; ov: (initial, 2D, 3D) overflow."""
    rt._router_state = dict(state, routes=rt)
    if dev.type == 'cuda':
        torch.cuda.synchronize(dev)
    t_cap, t_tree, t_2d, t_la = times
    return {'wirelength_um': rt.wirelength(g['tile']), 'vias': rt.vias(), 'branches': B,
            'nets_routed': int(routed.sum()), 'overflow_initial': ov[0], 'overflow_2d': ov[1], 'overflow_3d': ov[2],
            'iterations': it, 'la_rounds': la_rounds, 'seconds': time.time() - t0, 'seconds_capacity': t_cap,
            'seconds_tree': t_tree - t_cap, 'seconds_2d': t_2d - t_tree, 'seconds_layers': t_la - t_2d,
            'tile': g['tile'], 'grid': (g['nx'], g['ny']), 'incremental': incremental, 'nets_rerouted': rerouted,
            'trees_flute': n_flute, 'engine': 'pattern'}


def _setup(d, pos, adjustment, layers):
    """The inputs of global_route and of attar.algo.cugr: (g, h3, v3) as attar.eval.rules.routing.capacity; per pin pt, gp,
    play (pins_from_ir), its net p_net; per net its pin count deg; ok: the pins of nets with 2+ pins; E nets."""
    from ..rules import routing as R
    g, h3, v3 = R.capacity(d, adjustment=adjustment, layers=layers, pos=pos)
    lo0, hi0 = g['layers']
    pt, gp, play = pins_from_ir(d, g, lo0 + 1, hi0 + 1, pos)
    n_ptr = d.raw['n_ptr'].astype(np.int64)
    E = len(n_ptr) - 1
    p_net = np.repeat(np.arange(E), np.diff(n_ptr))
    deg = np.diff(n_ptr)
    ok = deg[p_net] >= 2
    return g, h3, v3, pt, gp, play, p_net, deg, ok, E


def global_route(d, *args, engine=None, timing=False, **kw):
    """Route every net of d at pos (default: its placement). Returns (GlobalRoutes, stats).
    engine: 'pattern' (the default): this module, the evaluation router, aligned with OpenROAD's grt (its pins, trees,
    capacities and routes; _route_pattern's arguments). 'cugr': the global routing engine attar.algo.global_route
    (CUGR-style 3D routing: much less overflow and fewer vias, routes of its own; its arguments by keyword).
    'instantgr': attar.algo.instantgr (InstantGR 2.0's flow: CUGR 2.0's first two stages, once each, on conflict-free
    batches, with subnets and flexible layer transitions; cugr's inputs, cost model and layer DP; docs/instantgr.md).
    timing=True: timing-driven global routing on the cugr engine (attar.algo.tdgr.route; it implies engine='cugr',
    and engine='pattern' with it is an error): plain cugr, static timing on its routes, then cugr again with each wire
    and via of the critical nets also costing its change of their sinks' weighted Elmore delay (needs the design's
    timing; tdgr.route's arguments, and cugr's, by keyword). stats['engine'] names the one that ran.
    hotspot=True (any engine; hotspot_params: its parameters): when overflow remains, attar.algo.hotspot.repair on
    the routes (never more overflow; routes without overflow as they are). With engine='pattern' the repaired routes
    carry no router state: previous= with them routes in full."""
    if isinstance(timing, (bool, int, np.bool_, np.integer)):     # (timing=1, np.True_: as True; 0: as False)
        timing = bool(timing)
    elif timing is not None and not isinstance(timing, dict):
        raise TypeError('global_route: timing is True / False or the cugr engine\'s timing= dict, not %r'
                        % type(timing).__name__)
    if timing is True:
        if engine not in (None, 'cugr'):
            raise ValueError("global_route(timing=True) routes with the cugr engine, not engine=%r" % (engine,))
        if kw.pop('previous', None) is not None:
            raise ValueError("global_route(timing=True) does not route incrementally: previous= is for "
                             "engine='pattern'")
        from ...algo.tdgr import route as tdgr_route
        names = ('pos', 'adjustment', 'layers', 'device', 'verbose')
        if len(args) > len(names):
            raise TypeError('global_route(timing=True) takes at most %d positional arguments after d (%s), not %d'
                            % (len(names), ', '.join(names), len(args)))
        for k, v in zip(names, args):
            if k in kw:
                raise TypeError('global_route() got multiple values for argument %r' % k)
            kw[k] = v
        hotspot, hp = kw.pop('hotspot', False), kw.pop('hotspot_params', None)
        if hp:
            from ...algo.hotspot import check_params
            check_params(hp, 'global_route(timing=True)', hotspot)
        rt, st = tdgr_route(d, **kw)
        if hotspot:                             # (after the timing-driven routing, as cugr's hotspot=True)
            rt, st = _hotspot(d, rt, st, hp, kw)
        return rt, st
    if timing not in (False, None):     # the cugr engine's own timing= dict (attar.algo.tdgr.timing_inputs)
        if engine != 'cugr':
            raise ValueError("global_route: a timing= dict is the cugr engine's (engine='cugr')")
        kw['timing'] = timing
    engine = engine or 'pattern'
    if engine == 'cugr':
        if kw.get('previous') is not None:
            raise ValueError("global_route(engine='cugr') does not route incrementally: previous= is for "
                             "engine='pattern'")
        kw.pop('previous', None)
        from ...algo.cugr import global_route as cugr_route
        return cugr_route(d, *args, **kw)
    if engine == 'instantgr':
        if kw.pop('previous', None) is not None:
            raise ValueError("global_route(engine='instantgr') does not route incrementally")
        from ...algo.instantgr import global_route as instantgr_route
        return instantgr_route(d, *args, **kw)
    if engine != 'pattern':
        raise ValueError("global_route: engine is 'pattern', 'cugr' or 'instantgr', not %r" % (engine,))
    hotspot, hp = kw.pop('hotspot', False), kw.pop('hotspot_params', None)
    if hp:
        from ...algo.hotspot import check_params
        check_params(hp, 'global_route', hotspot)
    cap = []
    rt, st = _route_pattern(d, *args, _capacity=cap if hotspot else None, **kw)
    if hotspot:
        kw.update(zip(('pos', 'adjustment', 'layers'), args))
        rt, st = _hotspot(d, rt, st, hp, kw, capacity=cap[0], verbose=True)     # (_route_pattern's default)
    return rt, st


def _hotspot(d, rt, st, hp, kw, capacity=None, verbose=False):
    """hotspot=True: attar.algo.hotspot.after_routing (shared with the cugr engine's hotspot=True); capacity: the
    router's (g, h3, v3), built again when None; verbose: the router's default, when kw does not set it."""
    from ...algo.hotspot import after_routing
    return after_routing(d, rt, st, hp, pos=kw.get('pos'), adjustment=kw.get('adjustment'), layers=kw.get('layers'),
                         verbose=kw.get('verbose', verbose), capacity=capacity)


def _route_pattern(d, pos=None, adjustment=None, layers=None, iterations=30, batches=8, margin=10, via=2.0, pres=0.5,
                   pres_grow=1.2, pres_max=100.0, hist=1.0, la_batches=64, la_step=0.5, la_iterations=10, la_chunk=10,
                   device=None, verbose=True, previous=None, max_changed=0.3, _capacity=None):
    """global_route(engine='pattern'): the evaluation router.
    previous: routes this function made for d earlier (the same netlist and parameters): route again only the nets
    with a pin in another gcell or on another layer (incremental, as OpenROAD's grt -incremental): their old routes are
    ripped up and they are routed against the others, which stay as they were (also in the negotiation and the layer
    assignment). The result is not what a full route would give: the other nets do not move out of their way. More
    than max_changed of the nets changed: a full route. _capacity: a list the router's (g, h3, v3) is appended to
    (for hotspot=True)."""
    t0 = time.time()
    dev = torch.device(device) if device is not None else d.device
    params = (adjustment, layers, iterations, batches, margin, via, pres, pres_grow, pres_max, hist, la_batches, la_step,
              la_iterations, la_chunk, str(dev))
    g, h3, v3, pt, gp, play, p_net, deg, ok, E = _setup(d, pos, adjustment, layers)
    if _capacity is not None:
        _capacity.append((g, h3, v3))
    lo0, hi0 = g['layers']                              # 0-based layer indices of the routing range
    lo = lo0 + 1                                        # routing level
    tile, nx, ny = g['tile'], g['nx'], g['ny']
    horiz = np.asarray(g['horizontal']).astype(bool)
    t_cap = time.time() - t0
    st = getattr(previous, '_router_state', None) if previous is not None else None
    if st is not None and (st['params'] != params or st['grid'] != (nx, ny, tile, lo0, hi0) or len(st['gp']) != len(gp)):
        st = None
    if st is not None:
        moved = (st['gp'] != gp).any(1) | (st['play'] != play)
        changed = np.zeros(E, bool); changed[p_net[moved]] = True
        if int(changed.sum()) <= max_changed * E:
            return _reroute(d, st, changed, g, h3, v3, pt, gp, play, p_net, deg, ok, E, params, t0, t_cap, verbose)
    iterm, drv = grt_pin_roles(d)
    e, enet, n_flute = _net_branches(gp, p_net, deg, E, nx, ny, play=play, iterm=iterm, drv=drv, check=True)
    t_tree = time.time() - t0
    seg = torch.as_tensor(e, device=dev)
    B = len(seg)
    G = _grid2d(h3, v3, lo0, hi0, dev)
    typ = torch.zeros(B, dtype=torch.long, device=dev); mid = seg[:, 2].clone()      # L: horizontal first
    G.usage(_pieces(seg, typ, mid)); G.costs(pres)
    ov0, _ = G.overflow()
    tot = ov0
    it = 0
    for it in range(iterations):
        if tot <= 0:
            break
        G.costs(pres, hist=hist)
        hb = torch.as_tensor(_hash(np.arange(B, dtype=np.int64), it) % batches, device=dev)
        for b in range(batches):
            over = G.path(seg, typ, mid, over=True) > 0
            rip = over & (hb == b)
            if not bool(rip.any()):
                continue
            keep = ~rip
            G.usage(_pieces(seg[keep], typ[keep], mid[keep])); G.costs(pres)
            ri = torch.nonzero(rip).flatten()
            t_, m_ = G.best(seg[ri], margin, via)
            typ[ri], mid[ri] = t_, m_
            G.usage(_pieces(seg, typ, mid)); G.costs(pres)
        pres = min(pres_max, pres * pres_grow)
        tot, mx = G.overflow()
        if verbose and (it < 3 or it % 5 == 4):
            print('  gr: iteration %d overflow %d (max %d)' % (it, tot, mx))
    t_2d = time.time() - t0
    ov2d = tot
    # layer assignment: chunks of at most la_chunk gcells, each on its own layer (a run may change layer on the way, as
    # FastRoute's layer assignment does); consecutive chunks of a piece on one layer are merged back into one segment
    P0 = _pieces(seg, typ, mid)                         # (branch, dir, line, a, b)
    P, pid, plen0 = _chunks(P0, la_chunk, dev)
    Pl = torch.zeros(len(P), dtype=torch.long, device=dev)
    LA = _Layers(h3, v3, lo0, hi0, horiz, dev, la_step)
    order = torch.argsort(plen0[pid], stable=True)      # shortest pieces first (a chunk ranks as its piece)
    la_rounds = _assign_layers(LA, P, Pl, order, la_batches, la_iterations)
    ov3d = LA.overflow()
    t_la = time.time() - t0
    rt, routed = _assemble(d, P, Pl, pid, enet, pt, gp, play, p_net, ok, E, g, lo)
    state = {'params': params, 'grid': (nx, ny, tile, lo0, hi0), 'gp': gp, 'play': play, 'seg': seg, 'enet': enet,
             'typ': typ, 'mid': mid, 'hh': G.hh, 'hv': G.hv, 'P': P, 'pid': pid, 'Pl': Pl}
    stats = _finish(rt, routed, state, dev, t0, (t_cap, t_tree, t_2d, t_la), B, (ov0, ov2d, ov3d), it, la_rounds, g,
                    False, int((deg >= 2).sum()), n_flute)
    if verbose:
        print('  gr: %d nets, %d branches, WL %d um, %d vias, overflow 2D %d / 3D %d, %.2fs'
              % (stats['nets_routed'], B, stats['wirelength_um'], stats['vias'], ov2d, ov3d, stats['seconds']))
    return rt, stats


def _reroute(d, st, changed, g, h3, v3, pt, gp, play, p_net, deg, ok, E, params, t0, t_cap, verbose):
    """global_route(previous=...): the nets in `changed` ripped up and routed again against the others' routes."""
    (_, _, iterations, batches, margin, via, pres, pres_grow, pres_max, hist, la_batches, la_step, la_iterations,
     la_chunk, devname) = params
    dev = torch.device(devname)
    lo0, hi0 = g['layers']
    lo = lo0 + 1
    tile, nx, ny = g['tile'], g['nx'], g['ny']
    horiz = np.asarray(g['horizontal']).astype(bool)
    # branches: the unchanged nets' as they were, then the changed nets' new trees
    keep_np = ~changed[st['enet']]
    keep = torch.as_tensor(keep_np, device=dev)
    iterm, drv = grt_pin_roles(d)
    e_n, enet_n, n_flute = _net_branches(gp, p_net, deg, E, nx, ny, nets=changed, play=play, iterm=iterm, drv=drv,
                                         check=True)
    seg_n = torch.as_tensor(e_n, device=dev).reshape(-1, 4)
    nk = int(keep_np.sum())
    seg = torch.cat([st['seg'][keep], seg_n])
    enet = np.concatenate([st['enet'][keep_np], enet_n])
    B = len(seg)
    t_tree = time.time() - t0
    G = _grid2d(h3, v3, lo0, hi0, dev)
    if st['hh'].shape == G.hh.shape:
        G.hh, G.hv = st['hh'].clone(), st['hv'].clone()     # the congestion history so far
    typ = torch.cat([st['typ'][keep], torch.zeros(len(seg_n), dtype=torch.long, device=dev)])
    mid = torch.cat([st['mid'][keep], seg_n[:, 2].clone()])
    G.usage(_pieces(seg[:nk], typ[:nk], mid[:nk])); G.costs(pres)
    if len(seg_n):                                      # the new branches: the cheapest pattern among the others
        t_, m_ = G.best(seg_n, margin, via)
        typ[nk:], mid[nk:] = t_, m_
    G.usage(_pieces(seg, typ, mid)); G.costs(pres)
    ov0, _ = G.overflow()
    mov = torch.arange(nk, B, device=dev)               # the new branches: the only ones that move
    tot = ov0
    it = 0
    best_n, stall = None, 0
    for it in range(iterations):                        # negotiation among the new branches only
        n_over = int((G.path(seg[mov], typ[mov], mid[mov], over=True) > 0).sum()) if len(mov) else 0
        if n_over == 0:
            break
        if best_n is not None and n_over >= best_n:     # no fewer new branches over capacity: stop after three
            stall += 1
            if stall >= 3:
                break
        else:
            best_n, stall = n_over, 0
        G.costs(pres, hist=hist)
        hb = torch.as_tensor(_hash(np.arange(nk, B, dtype=np.int64), it) % batches, device=dev)
        for b in range(batches):
            rip = (G.path(seg[mov], typ[mov], mid[mov], over=True) > 0) & (hb == b)
            if not bool(rip.any()):
                continue
            ri = mov[rip]
            G.add(_pieces(seg[ri], typ[ri], mid[ri]), -1); G.costs(pres)
            t_, m_ = G.best(seg[ri], margin, via)
            typ[ri], mid[ri] = t_, m_
            G.add(_pieces(seg[ri], typ[ri], mid[ri]), 1); G.costs(pres)
        pres = min(pres_max, pres * pres_grow)
        tot, _ = G.overflow()
    t_2d = time.time() - t0
    # layers: the unchanged nets' chunks keep theirs; the new chunks are assigned against them
    kc = torch.as_tensor(keep_np, device=dev)[st['P'][:, 0]]
    remap = torch.cumsum(keep.long(), 0) - 1               # old branch -> its index among the kept
    P_k = st['P'][kc].clone(); P_k[:, 0] = remap[P_k[:, 0]]
    Pl_k = st['Pl'][kc].clone()
    _, pid_k = torch.unique_consecutive(st['pid'][kc], return_inverse=True)
    P0_n = _pieces(seg_n, typ[nk:], mid[nk:])
    P0_n[:, 0] += nk
    P_n, pid_n, plen_n = _chunks(P0_n, la_chunk, dev)
    n0 = int(pid_k.max()) + 1 if len(pid_k) else 0
    P = torch.cat([P_k, P_n]); pid = torch.cat([pid_k, pid_n + n0])
    Pl = torch.cat([Pl_k, torch.zeros(len(P_n), dtype=torch.long, device=dev)])
    LA = _Layers(h3, v3, lo0, hi0, horiz, dev, la_step)
    if len(P_k):
        LA.add(P, Pl, torch.arange(len(P_k), device=dev), 1)
    K = len(P_k)
    order = torch.argsort(plen_n[pid_n], stable=True) + K
    la_rounds = _assign_layers(LA, P, Pl, order, la_batches, la_iterations, first=K)
    ov3d = LA.overflow()
    t_la = time.time() - t0
    rt, routed = _assemble(d, P[K:], Pl[K:], pid[K:], enet, pt, gp, play, p_net, ok, E, g, lo, changed=changed,
                           prev=st['routes'])
    state = {'params': params, 'grid': (nx, ny, tile, lo0, hi0), 'gp': gp, 'play': play, 'seg': seg, 'enet': enet,
             'typ': typ, 'mid': mid, 'hh': G.hh, 'hv': G.hv, 'P': P, 'pid': pid, 'Pl': Pl}
    stats = _finish(rt, routed, state, dev, t0, (t_cap, t_tree, t_2d, t_la), B, (ov0, tot, ov3d), it, la_rounds, g,
                    True, int(changed.sum()), n_flute)
    if verbose:
        print('  gr (incremental): %d of %d nets rerouted, WL %d um, %d vias, overflow 2D %d / 3D %d, %.2fs'
              % (stats['nets_rerouted'], E, stats['wirelength_um'], stats['vias'], tot, ov3d, stats['seconds']))
    return rt, stats

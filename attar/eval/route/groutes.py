"""Global routes of a design (the solution state global routing produces; Timer(parasitics='global_routing') reads it).

A GlobalRoutes holds, as OpenROAD's GlobalRouter keeps them (grt::GRoute, grt::PinGridLocation):
  segments  per net, 3D segments between gcell centers: (x0, y0, l0, x1, y1, l1), dbu and routing level (1 = the
            first routing layer, names['layers'][0]); a via has x0 == x1, y0 == y1, l0 != l1
  pins      per pin of a routed net, where the route meets it: pt (the pin's position, GlobalRouter's
            makeItermPins / makeBtermPins: the lower-left corner of its last routing-layer shape), grid (its gcell's
            center, Pin::getOnGridPosition) and conn_layer (Pin::getConnectionLayer); -1 where unknown
Routes come from Attar's router (attar.eval.route) or are read from OpenROAD's write_global_route_segments output
(read_segments) with its pins (pins_from_shapes + read_pin_locations): an explicit input, never a filled-in fact.
"""
import os

import numpy as np

from ... import _d2h
from ...orient import ABCD, place_rect, place_rects, placed_box, rotate


def _norm(name):
    return name.replace('\\', '')


class GlobalRoutes:
    """seg_net (S,), seg (S, 6) int64; pin_pt (P, 2), pin_grid (P, 2), pin_layer (P,) int64 per pin of the design
    (-1: unknown); min_layer: the lowest routing level (GlobalRouter::getMinRoutingLayer); source: where they came
    from."""

    def __init__(self, d, seg_net, seg, pin_pt=None, pin_grid=None, pin_layer=None, min_layer=1, source=''):
        P = len(d.raw['p_cell'])
        self.E = len(d.raw['n_ptr']) - 1
        self.seg_net = np.asarray(seg_net, np.int64)
        self.seg = np.asarray(seg, np.int64).reshape(-1, 6)
        self.pin_pt = np.full((P, 2), -1, np.int64) if pin_pt is None else np.asarray(pin_pt, np.int64)
        self.pin_grid = np.full((P, 2), -1, np.int64) if pin_grid is None else np.asarray(pin_grid, np.int64)
        self.pin_layer = np.full(P, -1, np.int64) if pin_layer is None else np.asarray(pin_layer, np.int64)
        self.min_layer = int(min_layer)
        self.source = source
        self.dbu = d.dbu

    def routed(self):
        """Per net: has a non-empty route."""
        r = np.zeros(self.E, bool)
        r[self.seg_net] = True
        return r

    def wirelength(self, tile, per_net=False):
        """Wire length as grt reports it (GlobalRouter::computeNetWirelength, 'Total wirelength'): every segment of
        non-zero length counts its length plus one gcell (tile, dbu); vias count nothing. per_net: um per net, else
        the total in whole um (grt divides the dbu sum by the DEF units)."""
        s = self.seg
        L = np.abs(s[:, 3] - s[:, 0]) + np.abs(s[:, 4] - s[:, 1])
        L = np.where(L > 0, L + int(tile), 0)
        per = np.bincount(self.seg_net, L, minlength=self.E)
        if per_net:
            return per / self.dbu
        return int(per.sum()) // int(round(self.dbu))

    def vias(self):
        """Number of vias (one per routing level crossed)."""
        s = self.seg
        return int(np.abs(s[:, 5] - s[:, 2]).sum())


def pin_names(d):
    """Per pin of the design, its OpenROAD name: 'instance/pin' for a cell pin, the port name for an IO pin."""
    a, n = d.raw, d.names
    mp = [p for pins in n['master_pins'] for p in pins]
    cells = n['cells']
    out = []
    for c, m in zip(a['p_cell'].tolist(), a['p_mpin'].tolist()):
        out.append(_norm(cells[c]) if m < 0 else '%s/%s' % (_norm(cells[c]), mp[m]))
    return out


def read_segments(d, path, min_layer=None, source=None):
    """OpenROAD's write_global_route_segments output -> GlobalRoutes (segments only; pins: set them with
    pins_from_shapes / read_pin_locations). Layer names are the IR's routing layers."""
    lid = {nm: i + 1 for i, nm in enumerate(d.names['layers'])}
    nid = {_norm(nm): i for i, nm in enumerate(d.names['nets'])}
    seg_net, seg = [], []
    cur = -1
    missing = 0
    with open(path) as f:
        for line in f:
            t = line.split()
            if not t or t[0] in ('(', ')'):
                continue
            if len(t) == 1:
                cur = nid.get(_norm(t[0]), -1)
                missing += cur < 0
            elif len(t) == 6 and cur >= 0:
                seg_net.append(cur)
                seg.append((int(t[0]), int(t[1]), lid[t[2]], int(t[3]), int(t[4]), lid[t[5]]))
    if missing:
        raise ValueError('%d routed nets of %s are not in the design' % (missing, os.path.basename(path)))
    if min_layer is None:
        r = d.manifest.get('routing') or {}
        min_layer = lid[r['layers'][0]] if r.get('layers') else 1
    return GlobalRoutes(d, seg_net, seg, min_layer=min_layer,
                        source=source or 'write_global_route_segments %s' % os.path.basename(path))


def read_pin_locations(d, path):
    """OpenROAD's grt::write_pin_locations output -> (pin_grid (P, 2), found (P,) bool): each pin's on-grid position."""
    pid = {nm: i for i, nm in enumerate(pin_names(d))}
    P = len(pid)
    grid = np.full((P, 2), -1, np.int64)
    with open(path) as f:
        for line in f:
            t = line.split()
            if len(t) == 3 and not t[1].lstrip('-').isdigit() or len(t) != 3:
                continue
            p = pid.get(_norm(t[0]))
            if p is not None:
                grid[p] = (int(t[1]), int(t[2]))
    return grid, grid[:, 0] >= 0


# -- grt's pin model (GlobalRouter::makeItermPins / makeBtermPins, Pin, findOnGridPositions without access points) ----
def read_shapes(path):
    """A shape dump (tools/gr_truth.py dump_shapes): ({master: {'type', 'w', 'h', 'block', 'pad', 'pins': {pin: [(level,
    x0, y0, x1, y1), ...]}}}, {port: [(level, x0, y0, x1, y1), ...]}, die). Only routing-layer shapes, in odb order."""
    masters, ports, die = {}, {}, None
    cur = None
    with open(path) as f:
        for line in f:
            t = line.split()
            if not t:
                continue
            if t[0] == 'M':
                cur = masters[t[1]] = {'type': t[2], 'w': int(t[3]), 'h': int(t[4]), 'block': t[5] == '1',
                                       'pad': t[6] == '1', 'pins': {}}
            elif t[0] == 'S' and t[3] == 'ROUTING':
                cur['pins'].setdefault(t[1], []).append((int(t[4]), int(t[5]), int(t[6]), int(t[7]), int(t[8])))
            elif t[0] == 'P' and t[3] == 'ROUTING':
                ports.setdefault(t[1], []).append((int(t[4]), int(t[5]), int(t[6]), int(t[7]), int(t[8])))
            elif t[0] == 'D':
                die = tuple(int(v) for v in t[1:5])
    return masters, ports, die


def _edge(boxes, bounds):
    """Pin::determineEdge's vote: the bounds' edge most of the pin's boxes are nearest to (n, s, e, w on ties)."""
    cnt = {'n': 0, 's': 0, 'e': 0, 'w': 0}
    for _, x0, y0, x1, y1 in boxes:
        dn, ds, de, dw = bounds[3] - y1, y0 - bounds[1], bounds[2] - x1, x0 - bounds[0]
        m = min(dn, ds, dw, de)
        cnt['n' if dn == m else 's' if ds == m else 'e' if de == m else 'w'] += 1
    best = max(cnt.values())
    return next(k for k in 'nsew' if cnt[k] == best)


def _tdiv(a, b):
    """C++ integer division (toward zero), as Grid::getPositionOnGrid divides; a may be an array."""
    q = np.abs(a) // b
    return np.where(np.asarray(a) < 0, -q, q) if isinstance(a, np.ndarray) else (-q if a < 0 else q)


def _on_grid(x0d, y0d, tile, nxg, nyg):
    """Grid::getPositionOnGrid: point -> the center of its gcell (C++ division; the last row / column takes a point
    on the far die edge)."""
    def on_grid(x, y):
        gx = _tdiv(x - x0d, tile); gy = _tdiv(y - y0d, tile)
        gx = gx - 1 if gx >= nxg else gx; gy = gy - 1 if gy >= nyg else gy
        return gx * tile + tile // 2 + x0d, gy * tile + tile // 2 + y0d
    return on_grid


def _pin_on_grid(bx, layers, edge_pin, bounds, on_grid, tile, tracks, horizontal):
    """One pin of grt's model (findOnGridPositions without access points, computePinPositionOnGrid): bx its routing
    shapes (level, x0, y0, x1, y1) at the placement in odb order, layers the levels it may connect on, edge_pin a macro /
    pad / IO pin (bounds: its instance's box or the die). Returns (pt, on-grid gcell center, connection level) or None
    (no shape on those layers)."""
    if not layers:
        return None
    pt = tuple(bx[-1][1:3])
    edge = None
    conn = layers[-1]
    if edge_pin:
        edge = _edge(bx, bounds)
        want_h = edge in 'ew'
        cand = [l for l in layers if horizontal is not None and bool(horizontal[l]) == want_h]
        if cand:
            conn = max(cand)
    boxes = [b for b in bx if b[0] == conn]
    cands = []
    last = None
    for _, x0, y0, x1, y1 in boxes:
        mx, my = (x0 + x1) // 2, (y0 + y1) // 2                 # getRectMiddle
        if edge is not None and max(x1 - x0, y1 - y0) >= tile:
            ex, ey = mx, my
            if edge == 'n':
                ey = y1
            elif edge == 's':
                ey = y0
            elif edge == 'e':
                ex = x1
            else:
                ex = x0
            last = on_grid(ex, ey)
        else:
            last = on_grid(mx, my)
        cands.append(last)
    best, votes = None, -1
    for c_ in cands:                                            # computePinPositionOnGrid: first most common
        k = cands.count(c_)
        if k > votes:
            best, votes = c_, k
    if best is None:
        best = tuple(pt)
    if tracks is not None and conn in tracks and last is not None:
        loc, pitch = tracks[conn]
        hz = bool(horizontal[conn])
        ux0 = min(b[1] for b in boxes); uy0 = min(b[2] for b in boxes)
        ux1 = max(b[3] for b in boxes); uy1 = max(b[4] for b in boxes)
        lo, hi = (uy0, uy1) if hz else (ux0, ux1)
        if pitch > 0 and float(hi - lo) / pitch <= 3:
            t1 = int(np.floor(np.float32(hi - loc) / np.float32(pitch))) * pitch + loc
            t2 = int(np.floor(np.float32(hi - loc) / np.float32(pitch) - 1)) * pitch + loc
            tp = None
            if not (lo <= t1 <= hi and lo <= t2 <= hi):
                if lo < t1 < hi:
                    tp = (last[0], t1) if hz else (t1, last[1])
                elif lo < t2 < hi:
                    tp = (last[0], t2) if hz else (t2, last[1])
            if tp is not None:
                g = on_grid(*tp)
                if g != best and ((hz and g[1] != best[1]) or (not hz and g[0] != best[0])):
                    best = g
    return pt, best, conn


def pins_from_shapes(d, routes, shapes, max_layer, tile, tracks=None, horizontal=None):
    """Fill routes.pin_pt / pin_grid / pin_layer from pin shapes (read_shapes) at the design's placement, as
    GlobalRouter does without access points: pt = the lower-left of the pin's last routing shape; connection layer =
    its highest layer up to max_layer (a macro / pad / IO pin: the highest one in the direction across its nearest
    instance / die edge); on-grid position = the most common gcell center of its connection-layer shapes' middles (a
    long macro / IO shape: the point near the edge), moved to a single track it overlaps (pinOverlapsWithSingleTrack).
    tracks: {level: (location, pitch)} of each layer's preferred-direction tracks; horizontal: per level (1-based)."""
    masters, ports, die = shapes
    a, n = d.raw, d.names
    dbu = d.dbu
    x0d, y0d = die[0], die[1]
    nxg, nyg = (die[2] - die[0]) // tile, (die[3] - die[1]) // tile

    on_grid = _on_grid(x0d, y0d, tile, nxg, nyg)

    mnames = n['masters']
    mp = n['master_pins']
    ptr = a['m_pin_ptr']
    pos = np.rint(d.pos.detach().double().cpu().numpy() * dbu).astype(np.int64)
    ori = d.orient.cpu().numpy()
    cm = a['c_master'].astype(np.int64)
    cells = n['cells']
    P = len(a['p_cell'])
    pt = np.full((P, 2), -1, np.int64); grid = np.full((P, 2), -1, np.int64); layer = np.full(P, -1, np.int64)
    for p, (c, m) in enumerate(zip(a['p_cell'].tolist(), a['p_mpin'].tolist())):
        if m < 0:                                                   # an IO pin: its port's shapes (die frame)
            bx = ports.get(_norm(cells[c]))
            if not bx:
                continue
            # boxes outside the die are clipped to it (makeBtermPins)
            bx = [(l, max(x0, die[0]), max(y0, die[1]), min(x1, die[2]), min(y1, die[3])) for l, x0, y0, x1, y1 in bx]
            bounds, edge_pin = die, True
            layers = sorted({b[0] for b in bx})
        else:
            mi = int(cm[c])
            mn = mnames[mi]
            info = masters.get(mn)
            if info is None:
                continue
            pin = mp[mi][m - int(ptr[mi])]
            raw = info['pins'].get(pin)
            if not raw:
                continue
            A, B, C, D = ABCD[int(ori[c])]
            w, h = info['w'], info['h']
            bx = [(r[0],) + place_rect(A, B, C, D, w, h, pos[c, 0], pos[c, 1], r[1:]) for r in raw]
            edge_pin = info['block'] or info['pad']
            bounds = placed_box(A, w, h, pos[c, 0], pos[c, 1])
            layers = sorted({b[0] for b in bx if b[0] <= max_layer})
        r = _pin_on_grid(bx, layers, edge_pin, bounds, on_grid, tile, tracks, horizontal)
        if r is None:
            continue
        pt[p], best, conn = r
        grid[p] = best
        layer[p] = conn
    routes.pin_pt, routes.pin_grid, routes.pin_layer = pt, grid, layer
    return routes


# -- grt's pin model from the IR (routing fact rm_pin + the frame DEF's IO pins) --------------------------------------
def _io_shapes(d, pos):
    """{IO cell: [(level, x0, y0, x1, y1), ...]} absolute, in DEF order: the shapes an export writes (Attar's own IO
    placement: export.pin_shapes; else the frame DEF's PORTs, at its placement, which fixed IO pins keep)."""
    import gzip
    import re
    lv = {nm: i + 1 for i, nm in enumerate(d.names['layers'])}
    out = {}
    if str(d.facts.get('floorplan.io', '')).startswith('naive') and d.io is not None and len(d.io):
        cid = {_norm(nm): i for i, nm in enumerate(d.names['cells'])}
        from ...io.export import pin_shapes
        xy = np.rint((d.pos if pos is None else pos).detach().double().cpu().numpy() * d.dbu).astype(np.int64)
        for nm, (x, y, _, lay, (a, b, c, e)) in pin_shapes(d, xy, d.dbu, d.tracks()).items():
            if lay in lv and _norm(nm) in cid:
                out[cid[_norm(nm)]] = [(lv[lay], x + a, y + b, x + c, y + e)]
        return out
    key = '_grt_io_frame'
    cached = getattr(d, key, None)
    if cached is not None and cached[0] == len(d.names['cells']):       # (netlist edits append cells)
        return cached[1]
    cid = {_norm(nm): i for i, nm in enumerate(d.names['cells'])}
    with gzip.open(os.path.join(d.path, 'frame.def.gz'), 'rt') as f:
        text = f.read()
    i0 = text.find('\nPINS '); i1 = text.find('\nEND PINS', i0)
    tok = re.compile(r'\+\s*LAYER\s+(\S+)\s*(?:MASK\s+\d+\s*)?\(\s*(-?\d+)\s+(-?\d+)\s*\)\s*\(\s*(-?\d+)\s+(-?\d+)\s*\)'
                     r'|\+\s*(?:PLACED|FIXED|COVER)\s*\(\s*(-?\d+)\s+(-?\d+)\s*\)\s*(\w+)|\+\s*PORT')
    for stmt in text[i0:i1].split(';')[1:]:
        t = stmt.split()
        if len(t) < 2 or t[0] != '-' or '+ SPECIAL' in stmt.replace('  ', ' '):
            continue
        c = cid.get(_norm(t[1]))
        if c is None:
            continue
        bx, port = [], []
        for m in tok.finditer(stmt):
            if m.group(1) is not None:
                port.append((m.group(1),) + tuple(int(v) for v in m.group(2, 3, 4, 5)))
            elif m.group(6) is not None:
                x, y, o = int(m.group(6)), int(m.group(7)), m.group(8)
                for lay, a, b, cc, e in port:
                    if lay in lv:
                        p1 = rotate(o, a, b); p2 = rotate(o, cc, e)
                        bx.append((lv[lay], x + min(p1[0], p2[0]), y + min(p1[1], p2[1]),
                                   x + max(p1[0], p2[0]), y + max(p1[1], p2[1])))
                port = []
        if bx:
            out[c] = bx
    setattr(d, key, (len(d.names['cells']), out))
    return out


def _std_pins_torch(dev, ps_all, nb_all, pc, mp, cm, ori, msz, cpos, MB, MV, rr, last_m, conn_m, tracks, names,
                    horiz, tile, x0d, y0d, nxg, nyg, pt, gc, layer, ok):
    """pins_from_ir_shapes' standard-cell pins on a GPU (torch; the same integers and float32 steps as its numpy
    loop): fills pt, gc, layer, ok at ps_all."""
    import torch
    T = lambda a: torch.as_tensor(np.ascontiguousarray(a), device=dev)  # noqa: E731

    def tdiv(a, b):
        q = torch.div(a.abs(), b, rounding_mode='floor')
        return torch.where(a < 0, -q, q)
    nl = len(names) + 2
    has_tab = T(np.array([lv in tracks for lv in range(nl)]))
    loc_tab = T(np.array([tracks.get(lv, (0, 0))[0] for lv in range(nl)], np.int64))
    pit_tab = T(np.array([tracks.get(lv, (0, 0))[1] for lv in range(nl)], np.int64))
    hz_tab = T(np.concatenate([[False], horiz, [False]]))
    big = np.iinfo(np.int64).max
    for nb in np.unique(nb_all).tolist():
        ps = ps_all[nb_all == nb]
        c = pc[ps]; m = mp[ps]
        A, B, C, D = (T(ori[c, k])[:, None] for k in range(4))
        mi = cm[c]
        w, h = T(msz[mi, 0])[:, None], T(msz[mi, 1])[:, None]
        x, y = T(cpos[c, 0])[:, None], T(cpos[c, 1])[:, None]
        ox = x - torch.clamp(A * w + B * h, max=0); oy = y - torch.clamp(C * w + D * h, max=0)

        def place(r):
            xa, xb = A * r[..., 0] + B * r[..., 1], A * r[..., 2] + B * r[..., 3]
            ya, yb = C * r[..., 0] + D * r[..., 1], C * r[..., 2] + D * r[..., 3]
            return (torch.minimum(xa, xb) + ox, torch.minimum(ya, yb) + oy, torch.maximum(xa, xb) + ox,
                    torch.maximum(ya, yb) + oy)
        bx0, by0, bx1, by1 = place(T(MB[m, :nb]))
        v = T(MV[m, :nb])
        lx0, ly0, _, _ = place(T(rr[last_m[m]])[:, None, :])
        mx, my = torch.div(bx0 + bx1, 2, rounding_mode='floor'), torch.div(by0 + by1, 2, rounding_mode='floor')
        gx = tdiv(mx - x0d, tile); gy = tdiv(my - y0d, tile)
        gx = torch.where(gx >= nxg, gx - 1, gx); gy = torch.where(gy >= nyg, gy - 1, gy)
        same = (gx[:, :, None] == gx[:, None, :]) & (gy[:, :, None] == gy[:, None, :]) & v[:, None, :]
        votes = torch.where(v, same.sum(2), -1)
        bi = (votes == votes.max(1, keepdim=True).values).int().argmax(1)          # first most common
        r_ = torch.arange(len(ps), device=dev)
        bgx, bgy = gx[r_, bi], gy[r_, bi]
        li = v.sum(1) - 1
        lgx, lgy = gx[r_, li], gy[r_, li]
        cl = T(conn_m[m])
        has_t, loc, pitch, hz = has_tab[cl], loc_tab[cl], pit_tab[cl], hz_tab[cl]
        ux0 = torch.where(v, bx0, big).min(1).values; uy0 = torch.where(v, by0, big).min(1).values
        ux1 = torch.where(v, bx1, -big).max(1).values; uy1 = torch.where(v, by1, -big).max(1).values
        lo = torch.where(hz, uy0, ux0); hi = torch.where(hz, uy1, ux1)
        q = (hi - loc).float() / pitch.float()
        t1 = torch.floor(q).long() * pitch + loc
        t2 = torch.floor(q - 1.0).long() * pitch + loc
        pp = torch.where(pitch > 0, pitch, 1)
        chk = has_t & (pitch > 0) & ((hi - lo).double() / pp.double() <= 3)
        both = (lo <= t1) & (t1 <= hi) & (lo <= t2) & (t2 <= hi)
        u1 = chk & ~both & (lo < t1) & (t1 < hi)
        u2 = chk & ~both & ~u1 & (lo < t2) & (t2 < hi)
        tv = torch.where(u1, t1, t2)
        tx = torch.where(hz, lgx * tile + tile // 2 + x0d, tv); ty = torch.where(hz, tv, lgy * tile + tile // 2 + y0d)
        ngx = tdiv(tx - x0d, tile); ngy = tdiv(ty - y0d, tile)
        ngx = torch.where(ngx >= nxg, ngx - 1, ngx); ngy = torch.where(ngy >= nyg, ngy - 1, ngy)
        mv = (u1 | u2) & ((ngx != bgx) | (ngy != bgy)) & torch.where(hz, ngy != bgy, ngx != bgx)
        bgx = torch.where(mv, ngx, bgx); bgy = torch.where(mv, ngy, bgy)
        out = torch.stack([lx0[:, 0], ly0[:, 0], bgx, bgy], 1).cpu().numpy()
        pt[ps] = out[:, :2]; gc[ps] = out[:, 2:]; layer[ps] = conn_m[m]; ok[ps] = True


def pins_from_ir_shapes(d, g, max_layer, pos=None):
    """grt's pins (GlobalRouter::makeItermPins / makeBtermPins, findOnGridPositions without access points,
    computePinPositionOnGrid; as pins_from_shapes, from the IR): per pin (pt (P, 2) dbu, gcell (P, 2) index, connection
    level (P,), ok (P,)) at pos (default the placement); ok False where the IR has no shape for the pin (IRs distilled
    before the routing fact had rm_pin: none). Standard-cell pins batched; macro / pad and IO pins one by one (few).
    g: attar.eval.rules.routing.grid / capacity's grid; max_layer: the highest routing level (1-based)."""
    from ...io.distill import M_BLOCK, M_PAD
    from ...io import st
    from ..rules import routing as R
    a = d.raw
    P = len(a['p_cell'])
    pt = np.full((P, 2), -1, np.int64); gc = np.full((P, 2), -1, np.int64); layer = np.full(P, -1, np.int64)
    ok = np.zeros(P, bool)
    t, _ = st.load(os.path.join(d.path, 'routing.safetensors'))
    if 'rm_pin' not in t:
        return pt, gc, layer, ok
    tile = int(g['tile']); x0d, y0d = int(g['die'][0]), int(g['die'][1]); nxg, nyg = int(g['nx']), int(g['ny'])
    die = tuple(int(v) for v in g['die'])
    horiz = np.asarray(g['horizontal']).astype(bool)
    tracks, horizontal = R.grt_tracks(d, g)
    names = d.names['layers']

    on_grid = _on_grid(x0d, y0d, tile, nxg, nyg)

    dbu = d.dbu
    P_ = d.pos if pos is None else pos
    cpos = np.rint(_d2h.numpy(P_.detach().double()) * dbu).astype(np.int64)
    ori = np.asarray(ABCD, np.int64)[_d2h.numpy(d.orient).astype(np.int64)]
    cm = a['c_master'].astype(np.int64); msz = a['m_size'].astype(np.int64)
    mcls = a['m_class']
    pc = a['p_cell'].astype(np.int64); mp = a['p_mpin'].astype(np.int64)
    # per master pin: its shapes in odb order (level, rect in the master frame)
    sel = t['rm_pin'] >= 0
    rp = t['rm_pin'][sel].astype(np.int64); rl = t['rm_layer'][sel].astype(np.int64) + 1
    rr = t['rm_rect'][sel].astype(np.int64)
    M = len(a['m_pin_box'])
    order = np.argsort(rp, kind='stable')
    rp, rl, rr = rp[order], rl[order], rr[order]
    sptr = np.searchsorted(rp, np.arange(M + 1))
    # standard-cell pins: connection level = their highest shape level <= max_layer; boxes on it (padded to K)
    std = (mp >= 0)
    std[std] = ~np.isin(mcls[cm[pc[std]]], (M_BLOCK, M_PAD))
    use = rl <= max_layer
    conn_m = np.full(M, -1, np.int64)
    np.maximum.at(conn_m, rp[use], rl[use])
    on_c = conn_m[rp] == rl
    cnt_c = np.bincount(rp[on_c], minlength=M)
    m_std = np.zeros(M, bool)                                   # master pins of standard cells (batched)
    m_std[mp[std]] = True
    K = max(1, int(cnt_c[m_std].max()) if m_std.any() else 1)
    cidx = np.cumsum(on_c) - 1                                    # rank of each conn box within its pin
    first_c = np.zeros(M, np.int64)
    if on_c.any():
        first_c[:] = np.searchsorted(np.nonzero(on_c)[0], sptr[:-1])
    MB = np.zeros((M, K, 4), np.int64); MV = np.zeros((M, K), bool)
    jj = np.nonzero(on_c)[0]
    kk = cidx[jj] - first_c[rp[jj]]
    jj, kk = jj[m_std[rp[jj]]], kk[m_std[rp[jj]]]
    MB[rp[jj], kk] = rr[jj]; MV[rp[jj], kk] = True
    last_m = np.where(sptr[1:] > sptr[:-1], sptr[1:] - 1, 0)    # the pin's last shape (pt)
    ps_all = np.nonzero(std & (conn_m[np.maximum(mp, 0)] > 0))[0]
    nb_all = cnt_c[mp[ps_all]]
    if d.device.type == 'cuda' and len(ps_all) >= 1 << 20:    # pays off on a GPU from ~1M pins
        _std_pins_torch(d.device, ps_all, nb_all, pc, mp, cm, ori, msz, cpos, MB, MV, rr, last_m, conn_m, tracks, names,
                        horiz, tile, x0d, y0d, nxg, nyg, pt, gc, layer, ok)
        ps_all = ps_all[:0]
    for nb in np.unique(nb_all[:len(ps_all)]).tolist():      # by box count: no padding beyond a pin's own
        ps = ps_all[nb_all == nb]
        c = pc[ps]; m = mp[ps]; mi = cm[c]
        A, B, C, D = (ori[c, k][:, None] for k in range(4))
        at = (A, B, C, D, msz[mi, 0][:, None], msz[mi, 1][:, None], cpos[c, 0][:, None], cpos[c, 1][:, None])
        bx0, by0, bx1, by1 = place_rects(*at, MB[m, :nb])
        v = MV[m, :nb]
        lx0, ly0, _, _ = place_rects(*at, rr[last_m[m]][:, None, :])
        pt[ps] = np.stack([lx0[:, 0], ly0[:, 0]], 1)
        mx, my = (bx0 + bx1) // 2, (by0 + by1) // 2
        gx = _tdiv(mx - x0d, tile); gy = _tdiv(my - y0d, tile)
        gx = np.where(gx >= nxg, gx - 1, gx); gy = np.where(gy >= nyg, gy - 1, gy)
        same = (gx[:, :, None] == gx[:, None, :]) & (gy[:, :, None] == gy[:, None, :]) & v[:, None, :]
        votes = np.where(v, same.sum(2), -1)
        bi = votes.argmax(1)                                      # first most common
        r_ = np.arange(len(ps))
        bgx, bgy = gx[r_, bi], gy[r_, bi]
        li = v.sum(1) - 1
        lgx, lgy = gx[r_, li], gy[r_, li]                         # `last`: the last box's
        # pinOverlapsWithSingleTrack
        cl = conn_m[m]
        has_t = np.array([l in tracks for l in range(len(names) + 2)])[cl]
        loc = np.array([tracks.get(l, (0, 0))[0] for l in range(len(names) + 2)], np.int64)[cl]
        pitch = np.array([tracks.get(l, (0, 0))[1] for l in range(len(names) + 2)], np.int64)[cl]
        hz = np.concatenate([[False], horiz, [False]])[cl]
        big = np.iinfo(np.int64).max
        ux0 = np.where(v, bx0, big).min(1); uy0 = np.where(v, by0, big).min(1)
        ux1 = np.where(v, bx1, -big).max(1); uy1 = np.where(v, by1, -big).max(1)
        lo = np.where(hz, uy0, ux0); hi = np.where(hz, uy1, ux1)
        with np.errstate(divide='ignore', invalid='ignore'):
            q = (hi - loc).astype(np.float32) / pitch.astype(np.float32)
            t1 = np.floor(q).astype(np.int64) * pitch + loc
            t2 = np.floor(q - np.float32(1)).astype(np.int64) * pitch + loc
            chk = has_t & (pitch > 0) & ((hi - lo).astype(np.float64) / np.where(pitch > 0, pitch, 1) <= 3)
        both = (lo <= t1) & (t1 <= hi) & (lo <= t2) & (t2 <= hi)
        u1 = chk & ~both & (lo < t1) & (t1 < hi)
        u2 = chk & ~both & ~u1 & (lo < t2) & (t2 < hi)
        tv = np.where(u1, t1, t2)
        ctr = lambda k: k * tile + tile // 2                      # noqa: E731
        tx = np.where(hz, ctr(lgx) + x0d, tv); ty = np.where(hz, tv, ctr(lgy) + y0d)
        ngx = _tdiv(tx - x0d, tile); ngy = _tdiv(ty - y0d, tile)
        ngx = np.where(ngx >= nxg, ngx - 1, ngx); ngy = np.where(ngy >= nyg, ngy - 1, ngy)
        mv = (u1 | u2) & ((ngx != bgx) | (ngy != bgy)) & np.where(hz, ngy != bgy, ngx != bgx)
        bgx = np.where(mv, ngx, bgx); bgy = np.where(mv, ngy, bgy)
        gc[ps] = np.stack([bgx, bgy], 1); layer[ps] = cl; ok[ps] = True
    # macro / pad pins and IO pins: one by one (_pin_on_grid, the rule the batch above vectorizes)
    def put(p, r):
        if r is not None:
            pt[p], best, layer[p] = r
            gc[p] = ((best[0] - x0d) // tile, (best[1] - y0d) // tile); ok[p] = True

    for p in np.nonzero((mp >= 0) & ~std)[0].tolist():
        c = int(pc[p]); m = int(mp[p]); mi = int(cm[c])
        s0, s1 = int(sptr[m]), int(sptr[m + 1])
        if s0 == s1:
            continue
        A, B, C, D = (int(v) for v in ori[c])
        w, h, x, y = int(msz[mi, 0]), int(msz[mi, 1]), int(cpos[c, 0]), int(cpos[c, 1])
        bx = [(l,) + place_rect(A, B, C, D, w, h, x, y, r) for l, r in zip(rl[s0:s1].tolist(), rr[s0:s1].tolist())]
        bounds = placed_box(A, w, h, x, y)
        put(p, _pin_on_grid(bx, sorted({b[0] for b in bx if b[0] <= max_layer}), True, bounds, on_grid, tile, tracks,
                            horizontal))
    io = _io_shapes(d, pos)
    for p in np.nonzero(mp < 0)[0].tolist():
        bx = io.get(int(pc[p]))
        if not bx:
            continue
        bx = [(l, max(x0, die[0]), max(y0, die[1]), min(x1, die[2]), min(y1, die[3])) for l, x0, y0, x1, y1 in bx]
        put(p, _pin_on_grid(bx, sorted({b[0] for b in bx}), True, die, on_grid, tile, tracks, horizontal))
    return pt, gc, layer, ok

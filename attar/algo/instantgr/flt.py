"""Flexible layer transition (FLT) for the DAG stage of attar.algo.instantgr (InstantGR 2.0: L. Xiao, S. Lin, J. Liu,
Q. Duan, T.-Y. Ho, E. F. Y. Young, "InstantGR: Scalable GPU parallelization for 3-D global routing", IEEE TCAD 45(1),
2026, Section V): a straight leg of a DAG link may change its layer once, at one of its candidate points.

A leg of k gcells from a to b: its candidate points a + j d (one direction or the other), j = 1 .. (k - 1) // d, with
d = max(k // 20, 1) (InstantGR 2.0's equidistant interpolation; every interior gcell when k < 20; the ends are left
out: a change there is a via of the bend or node already). Its cost from layer ls (at a) to la (at b), changing at p:
the wire a..p on ls, the via stack ls..la at p, the wire p..b on la; ls == la: the leg on its layer (edge_costs, the
precompute of InstantGR 2.0's Algorithm 3; best_points: the point of a pair, again from the same costs).

A link's picked layers (l1 -> f1 on its first leg, l2 -> f2 on its second, l3 at the child; f1 == l1, f2 == l2: no
change) become plain links (each leg on one layer) by a tree node at each change (pieces): the routes, demand and
vias as cugr's from there on.
"""
import torch

INF = float('inf')


def counts(a, b):
    """Per leg (a -> b) its step d and its number of candidate points."""
    k = (b - a).abs()
    d = torch.clamp(k // 20, min=1)
    return d, torch.clamp((k - 1) // d, min=0)


def _at(hz, line, t):
    """The gcell at coordinate t along a leg (horizontal: x = t on row line; vertical: y = t on column line)."""
    return torch.where(hz, t, line), torch.where(hz, line, t)


def edge_costs(G, hz, line, a, b):
    """Per leg (n,) its cost (n, L, L) from layer ls (at a) to la (at b), one change at most (inf where a layer cannot
    carry the leg, and between two layers when the leg has no candidate point)."""
    L = G.L
    W = G.leg(hz, line, a, b)                                   # (the leg on one layer)
    F = torch.full((len(a), L, L), INF, dtype=W.dtype, device=W.device)
    d, cnt = counts(a, b)
    sg = torch.where(b >= a, 1, -1)
    jm = int(cnt.max()) if len(cnt) else 0
    for j in range(1, jm + 1):
        ok = cnt >= j
        p = torch.where(ok, a + sg * j * d, a)
        wa, wb = G.leg(hz, line, a, p), G.leg(hz, line, p, b)
        V = G.vias(*_at(hz, line, p))
        c = wa[:, :, None] + wb[:, None, :] + (V[:, None, :] - V[:, :, None]).abs()
        F = torch.minimum(F, torch.where(ok[:, None, None], c, INF))
    eye = torch.eye(L, dtype=torch.bool, device=W.device)
    return torch.where(eye[None], W[:, :, None].expand(-1, L, L), F)


def best_points(G, hz, line, a, b, ls, la):
    """Per leg (n,) and its pair of layers (ls != la) its change point (the coordinate along the leg): the first of
    the least cost (as edge_costs' minima, in the order of the points)."""
    d, cnt = counts(a, b)
    n = len(a)
    jm = int(cnt.max()) if n else 0
    if not jm:
        return a.clone()
    sg = torch.where(b >= a, 1, -1)
    j = torch.arange(1, jm + 1, device=a.device)
    ok = cnt[:, None] >= j[None]                                  # (n, jm): all the points at once
    p = torch.where(ok, a[:, None] + (sg * d)[:, None] * j[None], a[:, None])
    r = lambda v: v[:, None].expand(n, jm).reshape(-1)  # noqa: E731
    hz_, line_, a_, b_, p_ = r(hz), r(line), r(a), r(b), p.reshape(-1)
    wa, wb = G.leg(hz_, line_, a_, p_), G.leg(hz_, line_, p_, b_)
    V = G.vias(*_at(hz_, line_, p_))
    ar = torch.arange(n * jm, device=a.device)
    ls_, la_ = r(ls), r(la)
    c = (wa[ar, ls_] + wb[ar, la_] + (V[ar, la_] - V[ar, ls_]).abs()).double().view(n, jm)
    c = torch.where(ok, c, INF)
    k = c.argmin(1)                                               # (the first of the least, as the points' order)
    return torch.where(torch.isfinite(c.min(1).values), p[torch.arange(n, device=a.device), k], a)


def change_points(G, px, py, cx, cy, typ, mid, l1, f1, l2, f2):
    """Per link (parent (px, py), child (cx, cy), candidate type and middle as cugr's) and its picked layers, the
    change points of its two legs (p1, p2; unused where f1 == l1 / f2 == l2)."""
    from ..cugr import _geometry
    legs, _ = _geometry(px, py, cx, cy, typ, mid)
    p1, p2 = legs[0][2].clone(), legs[1][2].clone()
    for k, (lg, ls, la, out) in enumerate(((legs[0], l1, f1, p1), (legs[1], l2, f2, p2))):
        m = torch.nonzero(ls != la).flatten()
        if len(m):
            hz, line, a, b = (v[m] for v in lg)
            out[m] = best_points(G, hz, line, a, b, ls[m], la[m])
    return p1, p2


def pieces(px, py, typ, mid, l1, f1, l2, f2, l3, p1, p2):
    """The plain links of picked links (parent (px, py) above each; typ, mid as cugr's; layers l1 -> f1 on leg 1,
    l2 -> f2 on leg 2, l3 at the child; change points p1, p2): a node q1 on leg 1 where f1 != l1 (mask c1), q2 on leg 2
    where f2 != l2 (c2). Returns c1, c2, the positions of q1 and q2 (x, y each), and per piece its fields: q1's link
    (under the parent; its span), q2's (under q1, else the parent; its span), the child's (under q2, else q1, else
    the parent): dicts of typ, mid, l1, l2, l3 (and lo, hi: the new node's via span)."""
    c1, c2 = f1 != l1, f2 != l2
    t0 = typ == 0
    q1 = (torch.where(t0, p1, px), torch.where(t0, py, p1))     # (leg 1: horizontal on row py at type 0)
    q2 = (torch.where(t0, mid, p2), torch.where(t0, p2, mid))   # (leg 2: on the middle line)
    a = {'typ': typ, 'mid': p1, 'l1': l1, 'l2': l1, 'l3': l1,                    # q1 up: straight on l1
         'lo': torch.minimum(l1, f1), 'hi': torch.maximum(l1, f1)}
    b = {'typ': typ, 'mid': mid, 'l1': f1, 'l2': l2, 'l3': l2,                   # q2 up: the bend, its leg 2 on l2
         'lo': torch.minimum(l2, f2), 'hi': torch.maximum(l2, f2)}
    c = {'typ': typ, 'mid': mid, 'l1': torch.where(c2, f2, f1), 'l2': torch.where(c2, f2, l2), 'l3': l3}
    return c1, c2, q1, q2, a, b, c


def commit(G, px, py, cx, cy, typ, mid, l1, f1, l2, f2, l3, p1, p2, sign=1):
    """The demand of picked links with layer changes (cugr's commit, on their pieces)."""
    from ..cugr import _commit
    from types import SimpleNamespace
    c1, c2, q1, q2, a, b, c = pieces(px, py, typ, mid, l1, f1, l2, f2, l3, p1, p2)
    i1, i2 = torch.nonzero(c1).flatten(), torch.nonzero(c2).flatten()
    # children, then their parents (pseudo nodes: the commit reads parent_t, x_t, y_t and the link fields)
    ch_x = torch.cat([q1[0][i1], q2[0][i2], cx]); ch_y = torch.cat([q1[1][i1], q2[1][i2], cy])
    b_px = torch.where(c1, q1[0], px); b_py = torch.where(c1, q1[1], py)
    c_px = torch.where(c2, q2[0], b_px); c_py = torch.where(c2, q2[1], b_py)
    pa_x = torch.cat([px[i1], b_px[i2], c_px]); pa_y = torch.cat([py[i1], b_py[i2], c_py])
    m = len(ch_x)
    T = {'x_t': torch.cat([ch_x, pa_x]), 'y_t': torch.cat([ch_y, pa_y]),
         'parent_t': torch.cat([torch.arange(m, 2 * m, device=px.device), torch.full_like(ch_x, -1)])}
    f = {k: torch.cat([a[k][i1], b[k][i2], c[k]]) for k in ('typ', 'mid', 'l1', 'l2', 'l3')}
    z = torch.zeros(m, dtype=f['typ'].dtype, device=px.device)
    sol = SimpleNamespace(**{k: torch.cat([v, z]) for k, v in f.items()})
    _commit(G, T, sol, torch.arange(m, device=px.device), sign)

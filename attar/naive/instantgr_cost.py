"""InstantGR's cost model (the ISPD 2024 contest's: InstantGR's graph.hpp, update_cost_ispd24) for attar.naive.instantgr,
as a _Grid3D whose costs() fills the same prefix sums cugr's layer DP reads (PH, PV, VC).

Overflow cost of a gcell edge of layer l with capacity c and demand d: short_l x f(c, d), f = exp(0.5 (d - c)) when
c > 0.001, else exp(1.5 d) (d > 0) or 0. A wire's cost per gcell edge: wl (one gcell of wire) + the overflow cost one
more wire adds, short_l x (f(c, d + 1) - f(c, d)) (at most 1e12). A via from layer l to l + 1 at a gcell: via_cost +
the overflow cost half a wire adds on each of layer l's two edges at the gcell (a whole one on the one edge at the
die's border). The weights in units of one gcell of wire: the ISPD 2024 benchmarks' (unit wire cost 0.00131579 per
DBU x 3800 DBU per gcell = 5; unit via cost 4: 0.8; unit short costs 5: 1.0).
"""
import torch

from .cugr import _Grid3D

ISPD24_VIA = 4.0 / (0.00131579 * 3800)          # 0.8 gcells of wire
ISPD24_SHORT = 5.0 / (0.00131579 * 3800)        # 1.0


def _f(c, d):
    return torch.where(c > 0.001, torch.exp(0.5 * (d - c)), torch.where(d > 0, torch.exp(1.5 * d), torch.zeros_like(d)))


def _inc(c, d, a, short):
    """The overflow cost demand a more adds (per layer weights short (L,)), at most 1e12."""
    c, d = c.double(), d.double()
    return ((_f(c, d + a) - _f(c, d)) * short[:, None, None]).clamp(max=1e12)


class Grid(_Grid3D):
    """cugr's _Grid3D with InstantGR's costs (short: per layer overflow weights; slope and via_area unused)."""

    def costs(self):
        L, nx, ny, dev = self.L, self.nx, self.ny, self.dev
        sh = self.short.double()
        okh, okv = self.okh[:, None, None], self.okv[:, None, None]
        ih = _inc(self.ch, self.dh, 1.0, sh) * okh
        iv = _inc(self.cv, self.dv, 1.0, sh) * okv
        eh = self.wl + ih + self.hh.double(); ev = self.wl + iv + self.hv.double()
        self.eh, self.ev = eh, ev
        self.PH = torch.cat([torch.zeros(L, ny, 1, dtype=eh.dtype, device=dev), eh.cumsum(2)], 2)
        self.PV = torch.cat([torch.zeros(L, nx, 1, dtype=ev.dtype, device=dev), ev.transpose(1, 2).cumsum(2)], 2)
        # vias: per layer and gcell the overflow cost of half a wire on the layer's edges on both sides
        side = torch.zeros(L, ny, nx, dtype=torch.float64, device=dev)
        if nx > 1:
            h5, h1 = _inc(self.ch, self.dh, 0.5, sh) * okh, ih
            s = torch.zeros(L, ny, nx, dtype=torch.float64, device=dev)
            s[:, :, 1:-1] = h5[:, :, 1:] + h5[:, :, :-1]
            s[:, :, 0] = h1[:, :, 0]; s[:, :, -1] = h1[:, :, -1]
            side += s
        if ny > 1:
            v5, v1 = _inc(self.cv, self.dv, 0.5, sh) * okv, iv
            s = torch.zeros(L, ny, nx, dtype=torch.float64, device=dev)
            s[:, 1:-1, :] = v5[:, 1:, :] + v5[:, :-1, :]
            s[:, 0, :] = v1[:, 0, :]; s[:, -1, :] = v1[:, -1, :]
            side += s
        step = self.via_cost + side[:-1]                       # (from layer l to l + 1: layer l's edges)
        self.VC = torch.cat([torch.zeros(1, ny, nx, dtype=torch.float64, device=dev), step.cumsum(0)], 0)
        self.full_costs = False


def wire_cost_view(G):
    """The maze's 2D view in InstantGR's costs, as CUGR 2.0's (capacity and demand of a direction's layers summed):
    horizontal [ny][nx - 1], vertical [ny - 1][nx], per gcell edge wl + the least short weight of the direction's
    layers x the overflow cost one more wire adds."""
    out = []
    for ok, c, dm in ((G.okh, G.ch, G.dh), (G.okv, G.cv, G.dv)):
        cap = (c * ok[:, None, None]).sum(0, keepdim=True)
        dem = (dm * ok[:, None, None]).sum(0, keepdim=True)
        sh = G.short[ok].min().double().reshape(1) if bool(ok.any()) else torch.zeros(1, dtype=torch.float64, device=G.dev)
        out.append(G.wl + _inc(cap, dem, 1.0, sh)[0])
    return out

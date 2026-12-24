"""Evaluator: measures a Design.

The Evaluator is the second main object next to Design. Each metric declares the facts it needs; what can be measured
follows from what the design has, as for capabilities. Implemented:
  hpwl, star_wirelength, steiner_wirelength (RSMT estimate, see attar/eval/metrics.py), rudy (congestion map),
  density_overflow (ePlace overflow), legality (rows, sites, overlaps; multi-row aware), timing (attar.eval.timing.sta: WNS,
  TNS, hold, on placement parasitics; Design.timing(routes=) times global routes), gr_overflow (GROV: RUDY demand
  against OpenROAD's gcell capacities),
  displacement (between two placements, as OpenROAD dpl reports it), pin_access (signal pins the router cannot reach
  past the PDN: attar.eval.rules.pin_access).
Not metrics here: global-route wirelength (Design.global_route returns it), thermal (not implemented).

Speed: one HPWL call is ~0.15 ms up to ~1M pins (launch-bound). Exact speed-ups:
  fast=True     CUDA graph for hpwl (0.22 -> 0.05 ms on 43k pins)
  compile=True  torch.compile for hpwl (0.34 -> 0.19 ms on 0.9M pins, 1.5 -> 0.9 ms on 4.3M)
  hpwl_batch    many placements at once: (B, N, 2) -> (B,)
"""
import torch

from . import metrics as M
from ..io.distill import ASIDE, MACRO, TERMINAL
from ..facts import MissingFacts
from ..kernels import Grid, default_bins

WL = {'netlist', 'cell_geometry', 'pin_offsets', 'placement'}
# metric -> (required facts, implemented)
METRICS = {
    'hpwl': (WL, True),
    'star_wirelength': (WL, True),
    'steiner_wirelength': (WL, True),
    'rudy': (WL | {'floorplan.die'}, True),
    'density_overflow': ({'cell_geometry', 'placement', 'floorplan.die'}, True),
    'legality': ({'cell_geometry', 'placement', 'rows'}, True),
    'displacement': ({'placement'}, True),
    'gr_wirelength': (WL | {'routing'}, False),
    'gr_overflow': (WL | {'routing', 'tracks', 'floorplan.die'}, True),
    'timing': (WL | {'pin_direction', 'timing'}, True),
    'pin_access': ({'cell_geometry', 'pin_offsets', 'placement', 'tracks', 'pdn'}, True),
    'thermal': ({'cell_geometry', 'placement', 'floorplan.die', 'timing'}, False),
}


class Evaluator:
    def __init__(self, design, fast=False, compile=False):
        """fast: CUDA-graph the HPWL kernels (CUDA only; positions are copied into a static buffer each call).
        compile: torch.compile the HPWL function (needs Triton)."""
        self.d = design
        self.dev = design.device
        self.fast = fast and self.dev.type == 'cuda'
        self.compile = compile
        self._key = None
        self._graph = None
        self._rows = None
        self._prepare()

    def __repr__(self):
        return '<Evaluator of %s on %s: %s>' % (self.d.manifest.get('design'), self.dev, ', '.join(self.available()))

    # -- what can be measured ---------------------------------------------------------------------------------------
    def available(self):
        have = self.d.present
        return sorted(m for m, (req, impl) in METRICS.items() if impl and req <= have)

    @staticmethod
    def _metric(metric):
        if metric not in METRICS:
            from ..design import _unknown
            raise _unknown('metric', metric, METRICS)
        return METRICS[metric]

    def missing(self, metric):
        req, impl = self._metric(metric)
        miss = sorted(req - self.d.present)
        return miss + ([] if impl else ['(not implemented yet)'])

    def _require(self, metric, pos):
        req, impl = self._metric(metric)
        if not impl:
            raise NotImplementedError('metric %r is listed but not implemented yet' % metric)
        miss = req - self.d.present - ({'placement'} if pos is not None else set())
        if miss:
            raise MissingFacts(self.d.manifest.get('design'), metric, miss)

    # -- shared state ---------------------------------------------------------------------------------------------------
    def _prepare(self):
        """Pin offsets from the cell lower-left and the net index; redone when orientations change. The net weights
        follow d.n_weight on every call (sync_weights)."""
        d = self.d
        key = (id(d.pin_off), id(d.size))
        if key == self._key:
            self.sync_weights()
            return
        self._key = key
        self.cell = d.p_cell
        self.off = (d.size[d.p_cell] / 2 + d.pin_off).contiguous()
        self.ptr = d.n_ptr
        self.deg = d.n_ptr[1:] - d.n_ptr[:-1]
        self.net = d.p_net
        self.E = len(self.deg)
        self.wmask = torch.where(self.deg >= 2, d.n_weight, torch.zeros_like(d.n_weight))
        self._w_seen = (d.n_weight, d.n_weight._version)
        self.idx4 = d.p_net[:, None].expand(-1, 4).contiguous()
        self.init = torch.full((self.E, 4), -float('inf'), device=self.dev)
        self._fn = self._hpwl_nets
        if self.compile:
            self._fn = torch.compile(self._hpwl_nets, mode='max-autotune-no-cudagraphs')
        self._graph = None

    def sync_weights(self):
        """The net weights as d.n_weight has them now, into wmask in place (CUDA graphs captured on wmask keep reading
        it). A change is seen by the tensor's identity and version counter: an in-place write (d.n_weight[k] = w,
        d.n_weight.mul_(2)) or a new tensor (d.n_weight = w). Returns True if the weights changed."""
        w = self.d.n_weight
        seen, ver = self._w_seen
        if w is seen and w._version == ver:
            return False
        if w.shape != self.wmask.shape:              # the netlist changed (nets added): everything again
            self._key = None
            self._prepare()
            return True
        self.wmask.copy_(torch.where(self.deg >= 2, w, torch.zeros_like(w)))
        self._w_seen = (w, w._version)
        return True

    def _pins(self, pos):
        return (self.d.pos if pos is None else pos)[self.cell] + self.off

    # -- HPWL ---------------------------------------------------------------------------------------------------------
    def _hpwl_nets(self, pos):
        """Per-net HPWL in one scatter: max over pins of (x, y, -x, -y) gives max x - min x + max y - min y."""
        p = pos[self.cell] + self.off
        m = self.init.scatter_reduce(0, self.idx4, torch.cat([p, -p], 1), 'amax', include_self=True)
        return torch.where(torch.isfinite(m), m, torch.zeros_like(m)).sum(1) * self.wmask

    def _graphed(self, pos):
        dev = pos.device                            # capture and replay on the design's GPU
        with torch.cuda.device(dev):
            if self._graph is None:
                self._static = pos.detach().clone()
                s = torch.cuda.Stream(dev); s.wait_stream(torch.cuda.current_stream(dev))
                with torch.cuda.stream(s):
                    for _ in range(3):
                        self._fn(self._static).sum()
                torch.cuda.current_stream(dev).wait_stream(s)
                self._graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(self._graph, stream=s):   # not torch's shared default capture stream
                    self._static_out = self._fn(self._static).sum()
            self._static.copy_(pos)
            self._graph.replay()
            return self._static_out.clone()

    def hpwl(self, pos=None):
        """Total weighted HPWL (0-d tensor, no host sync). pos: evaluate these positions instead of the design's."""
        self._require('hpwl', pos)
        self._prepare()
        p = self.d.pos if pos is None else pos
        if self.fast and not p.requires_grad and p.shape == self.d.pos.shape:
            return self._graphed(p)
        return self._fn(p).sum()

    def hpwl_per_net(self, pos=None):
        self._require('hpwl', pos)
        self._prepare()
        return self._hpwl_nets(self.d.pos if pos is None else pos)

    def hpwl_batch(self, pos):
        """HPWL of B placements at once: pos (B, N, 2) -> (B,). Memory grows with B x pins."""
        self._require('hpwl', pos)
        self._prepare()
        B = pos.shape[0]
        p = pos[:, self.cell] + self.off
        m = self.init[None].expand(B, -1, -1).scatter_reduce(1, self.idx4[None].expand(B, -1, -1), torch.cat([p, -p], 2),
                                                             'amax', include_self=True)
        return (torch.where(torch.isfinite(m), m, torch.zeros_like(m)).sum(2) * self.wmask).sum(1)

    # -- other wirelength models ------------------------------------------------------------------------------------
    def star_wirelength(self, pos=None, per_net=False):
        self._require('star_wirelength', pos); self._prepare()
        s = M.star(self._pins(pos), self.net, self.deg, self.E) * self.wmask
        return s if per_net else s.sum()

    def steiner_wirelength(self, pos=None, per_net=False):
        """RSMT estimate: exact for degree <= 3, else the shortest of single-trunk, RMST and star trees."""
        self._require('steiner_wirelength', pos); self._prepare()
        p = self._pins(pos)
        lo, hi = M.net_bbox(p, self.net, self.E)
        s = M.steiner(p, self.net, self.deg, self.ptr, self.E, lo, hi) * self.wmask
        return s if per_net else s.sum()

    # -- maps ---------------------------------------------------------------------------------------------------------
    def grid(self, bins=None, box=None):
        """A bin grid over the core (default) with ~sqrt(#cells) bins per side."""
        b = self.d.core_box[0] if box is None else box
        n = bins or default_bins(len(self.d.flags))
        nx, ny = (n, n) if isinstance(n, int) else n
        return Grid.over_box(b.tolist(), nx, ny, self.dev)

    def rudy(self, pos=None, bins=None):
        """RUDY congestion map (wire length per unit area, 1/um) and its statistics. Each net spreads
        HPWL / bbox area uniformly over its bounding box (width/height at least one bin)."""
        self._require('rudy', pos); self._prepare()
        g = self.grid(bins, self.d.die_box[0])
        p = self._pins(pos)
        lo, hi = M.net_bbox(p, self.net, self.E)
        ok = self.deg >= 2
        lo, hi, w = lo[ok], hi[ok], self.wmask[ok]
        c = (lo + hi) / 2
        sz = torch.maximum(hi - lo, torch.tensor([g.bw, g.bh], device=self.dev))
        lo, hi = c - sz / 2, c + sz / 2
        dens = w * (1 / sz[:, 0] + 1 / sz[:, 1])
        m = g.accumulate(lo[:, 0], lo[:, 1], hi[:, 0], hi[:, 1], dens) / g.bin_area
        v = m.flatten().sort(descending=True).values
        top = lambda f: v[:max(1, int(len(v) * f))].mean().item()
        return {'map': m, 'max': v[0].item(), 'mean': v.mean().item(), 'top0.5%': top(0.005), 'top1%': top(0.01),
                'top2%': top(0.02), 'top5%': top(0.05), 'bins': (g.nx, g.ny)}

    def density_overflow(self, pos=None, bins=None, target=1.0):
        """ePlace overflow: sum over bins of the movable area above target x free area, over the movable area."""
        self._require('density_overflow', pos)
        d = self.d
        g = self.grid(bins)
        p = d.pos if pos is None else pos
        mv = d.movable
        fx = ~mv & ((d.flags & (TERMINAL | ASIDE)) == 0)
        mov = g.accumulate(p[mv, 0], p[mv, 1], p[mv, 0] + d.size[mv, 0], p[mv, 1] + d.size[mv, 1],
                           torch.ones(int(mv.sum()), device=self.dev))
        fix = g.accumulate(p[fx, 0], p[fx, 1], p[fx, 0] + d.size[fx, 0], p[fx, 1] + d.size[fx, 1],
                           torch.ones(int(fx.sum()), device=self.dev)).clamp(max=g.bin_area)
        over = (mov - target * (g.bin_area - fix)).clamp(min=0).sum()
        return (over / d.size[mv].prod(1).sum()).item()

    # -- legality -----------------------------------------------------------------------------------------------------
    def _base_rows(self):
        """Base rows: the smallest row height; one entry per distinct row y (multi-height sites share the grid)."""
        if self._rows is None:
            d = self.d
            hb = d.row_h.min()
            base = d.row_h <= hb + 1e-6
            ys, inv = torch.unique(d.row_xy[base, 1], return_inverse=True)
            x0 = torch.full((len(ys),), float('inf'), device=self.dev).scatter_reduce(0, inv, d.row_box[base, 0], 'amin')
            x1 = torch.full((len(ys),), -float('inf'), device=self.dev).scatter_reduce(0, inv, d.row_box[base, 2], 'amax')
            sw = torch.zeros(len(ys), device=self.dev).scatter_reduce(0, inv, d.row_site_w[base], 'amax', include_self=False)
            self._rows = (hb.item(), ys, x0, x1, sw)
        return self._rows

    def legality(self, pos=None, tol=1e-3, per_cell=False, ignore=None):
        """Placement legality of the movable standard cells: on a row, on the site grid, inside the rows, no overlap
        with any other cell or fixed object. Multi-row cells occupy k = height / row height consecutive rows.
        'legal_checked': every rule Attar checks holds. 'unchecked': the placement rules the design states that it
        does not check (attar.eval.rules.scope: cell edge spacing, cells larger than their SIZE box, row types, hard
        placement blockages, fence regions, cell heights off the row grid), [{'rule', 'detail', 'count'}].
        'legal': True when legal_checked and nothing is unchecked, False when a checked rule fails, None (unknown)
        when every checked rule holds but some rule is not checked.
        per_cell: also 'illegal', a bool mask over the cells (the movable standard cells that break any of the rules;
        with the design's positions, cells not placed yet count as illegal). ignore: cells (bool mask) left out as
        obstacles: nothing counts as overlapping them (e.g. the cells about to be placed again)."""
        self._require('legality', pos)
        d = self.d
        p = d.pos if pos is None else pos
        hb, ys, rx0, rx1, sw = self._base_rows()
        R = len(ys)
        std = (d.flags & (MACRO | TERMINAL | ASIDE)) == 0
        mv = d.movable & std
        k = (d.size[:, 1] / hb).round().clamp(min=1).long()
        # row of the bottom edge
        r = torch.searchsorted(ys, p[:, 1] - tol).clamp(max=R - 1)
        on_row = (ys[r] - p[:, 1]).abs() < tol
        inside = on_row & (r + k <= R) & (p[:, 0] >= rx0[r] - tol) & (p[:, 0] + d.size[:, 0] <= rx1[r] + tol)
        inside0 = inside
        site = ((p[:, 0] - rx0[r]) / sw[r])
        on_site = (site - site.round()).abs() < tol / sw[r].clamp(min=1e-9)
        # overlap: every placed object appears in each base row it spans; sort by (row, x); compare with the running
        # maximum right edge of the earlier objects in the same row
        obj = (~((d.flags & (TERMINAL | ASIDE)) != 0)) & (d.placed if pos is None else torch.ones_like(d.placed))
        if ignore is not None:
            obj = obj & ~ignore
        y0 = p[:, 1]; y1 = p[:, 1] + d.size[:, 1]
        from .rules.rails import rows_spanned
        rlo, rhi = rows_spanned(ys, hb, y0, y1)                           # every row the object overlaps
        rlo = rlo.clamp(max=R)
        nrow = (rhi - rlo).clamp(min=0) * obj
        ids = torch.repeat_interleave(torch.arange(len(p), device=self.dev), nrow)
        rows = rlo[ids] + (torch.arange(len(ids), device=self.dev) - torch.repeat_interleave(torch.cumsum(nrow, 0) - nrow, nrow))
        xl = p[ids, 0]; xr = xl + d.size[ids, 0]
        span = float((rx1.max() - rx0.min()).item() + d.size[:, 0].max().item() + 1)
        order = torch.argsort(rows.double() * 4 * span + (xl - rx0.min()).double())
        rows, xl, xr, ids = rows[order], xl[order], xr[order], ids[order]
        run = torch.cummax(rows.double() * 4 * span + xr.double(), 0).values - rows.double() * 4 * span
        prev = torch.cat([torch.full((1,), -float('inf'), device=self.dev, dtype=run.dtype), run[:-1]])
        same = torch.cat([torch.zeros(1, dtype=torch.bool, device=self.dev), rows[1:] == rows[:-1]])
        hit = same & (xl.double() < prev - tol)
        bad = torch.zeros(len(p), dtype=torch.bool, device=self.dev)
        bad[ids[hit]] = True
        # the earlier object a hit overlaps is also involved: mark items whose right edge passes the next start
        nxt = torch.cat([xl[1:].double(), torch.full((1,), float('inf'), device=self.dev, dtype=run.dtype)])
        same_n = torch.cat([rows[1:] == rows[:-1], torch.zeros(1, dtype=torch.bool, device=self.dev)])
        bad[ids[same_n & (xr.double() > nxt + tol)]] = True
        # inside the rows also means not in a gap between the segments of a row it spans (rows cut around macros)
        from .rules.rails import row_gaps
        g_r, g_x0, g_x1 = row_gaps(d, ys)
        in_gap = torch.zeros(len(p), dtype=torch.bool, device=self.dev)
        if len(g_r):
            gkey = g_r.double() * 4 * span + (g_x0 - rx0.min()).double()
            j = torch.searchsorted(gkey, rows.double() * 4 * span + (xr - rx0.min()).double() - tol) - 1
            jc = j.clamp(min=0)
            hitg = (j >= 0) & (g_r[jc] == rows) & (g_x1[jc].double() > xl.double() + tol)
            in_gap[ids[hitg]] = True
        # rail parity (OpenROAD dpl powerCompatible): the cell's rails, flipped by its orientation, against the rows
        from .rules import rails as RL
        RI = RL.info(d, (ys, RL.base_rows(d)[5]))
        wrong_rail = torch.zeros(len(p), dtype=torch.bool, device=self.dev)
        if RI['known']:
            flip = torch.zeros(len(p), dtype=torch.bool, device=self.dev)
            for o in RL.FLIPS_Y:
                flip |= d.orient == o
            eb = torch.where(flip, RI['cell_top'], RI['cell_bot']); et = torch.where(flip, RI['cell_bot'], RI['cell_top'])
            rt_idx = (r + k - 1).clamp(max=R - 1)
            ok = RL._eq(eb, RI['row_bot'][r]) & RL._eq(et, RI['row_top'][rt_idx])
            wrong_rail = inside & ~ok
        inside = inside0 & ~in_gap
        n_mv = int(mv.sum())
        res = {'cells': n_mv, 'wrong_rail': int((mv & wrong_rail).sum()),
               'off_row': int((mv & ~on_row).sum()), 'outside_rows': int((mv & on_row & ~inside).sum()),
               'off_site': int((mv & inside & ~on_site).sum()), 'overlapping': int((mv & bad).sum())}
        # PDN: signal pins clear of the PG via metal on the pin layers (fact 'pdn', as OpenROAD's check_placement)
        if 'pdn' in self.d.facts:
            from .rules import pdn
            res['pdn_blocked'] = int((pdn.conflicts(self.d, pos=p) & mv).sum())
        ok = res['off_row'] == res['outside_rows'] == res['off_site'] == res['overlapping'] == res['wrong_rail'] \
            == res.get('pdn_blocked', 0) == 0
        from .rules.scope import unchecked
        res['unchecked'] = unchecked(self.d)
        res['legal_checked'] = ok
        res['legal'] = (None if res['unchecked'] else True) if ok else False
        if per_cell:
            ill = ~inside | ~on_site | bad | wrong_rail
            if pos is None:
                ill = ill | ~d.placed
            if 'pdn' in self.d.facts:
                from .rules import pdn
                ill = ill | pdn.conflicts(self.d, pos=p)
            res['illegal'] = mv & ill
        return res

    def pin_access(self, pos=None, per_pin=False, per_cell=False):
        """Signal pins the router cannot reach past the PDN (attar.eval.rules.pin_access): every access point of the pin
        (a track of the layer above crossing it) has a via landing closer than the layer's spacing to PG metal; pins
        below the lowest signal routing layer only (a pin on a routing layer can be left along that layer).
        On 988 routed Innovus runs of i3dPDK_NS3K the blocked pins are the signal-to-PG M1/M2 DRVs, one for one;
        OpenROAD dpl's PDN rule (legality()['pdn_blocked']) passes them. Signal-to-signal DRVs are not modelled.
        Returns {'blocked_pins', 'blocked_cells', 'signal_pins', 'checked_pins' (below the lowest routing layer),
        'access_points', 'blocked_access_points', 'off_track_pins' (of the checked pins)}; per_pin / per_cell add bool
        masks 'pins' (every pin) / 'cells' (every cell)."""
        self._require('pin_access', pos)
        from .rules import pin_access as PA
        d = self.d
        p = d.pos if pos is None else pos
        bp, st = PA.blocked_pins(d, pos=p)
        cells = torch.zeros(len(p), dtype=torch.bool, device=p.device)
        cells[d.p_cell[bp]] = True
        res = {'blocked_pins': int(bp.sum()), 'blocked_cells': int(cells.sum()), **st}
        if per_pin:
            res['pins'] = bp
        if per_cell:
            res['cells'] = cells
        return res

    def displacement(self, pos, ref=None, cells=None):
        """Displacement between two placements, as OpenROAD's detailed placer reports it (dpl Opendp::disp,
        findDisplacementStats): per cell the Manhattan distance of its lower-left corner, |dx| + |dy| (um).
        pos: the placement to measure; ref: the one it is measured from (default: the design's current positions);
        cells: the cells counted (bool mask or indices; default: the movable cells). Returns {'total', 'mean', 'max',
        'cells', 'moved'} in um (Python floats)."""
        self._require('displacement', None)
        d = self.d
        ref = d.pos if ref is None else ref
        sel = d.movable if cells is None else cells
        if sel.dtype == torch.bool:
            sel = torch.nonzero(sel).flatten()
        dd = (pos[sel].double() - ref[sel].double()).abs().sum(1)
        n = len(sel)
        return {'total': float(dd.sum()), 'mean': float(dd.mean()) if n else 0.0, 'max': float(dd.max()) if n else 0.0,
                'cells': n, 'moved': int((dd > 0).sum())}

    # -- report -------------------------------------------------------------------------------------------------------
    # metric -> its value in a report (plain Python numbers and dicts; maps left out)
    REPORT = {
        'hpwl': lambda ev, pos: ev.hpwl(pos).item(),
        'star_wirelength': lambda ev, pos: ev.star_wirelength(pos).item(),
        'steiner_wirelength': lambda ev, pos: ev.steiner_wirelength(pos).item(),
        'rudy': lambda ev, pos: {k: v for k, v in ev.rudy(pos).items() if k != 'map'},
        'density_overflow': lambda ev, pos: ev.density_overflow(pos),
        'legality': lambda ev, pos: ev.legality(pos),
        'displacement': lambda ev, pos: ev.displacement(pos) if pos is not None else {'total': 0.0, 'mean': 0.0,
                                                                                         'max': 0.0},
        'timing': lambda ev, pos: ev.d.timing(pos).summary(),
        'gr_overflow': lambda ev, pos: ev.d.gr_overflow(pos),
        'pin_access': lambda ev, pos: ev.pin_access(pos),
    }

    def evaluate(self, pos=None, metrics=('hpwl',)):
        """A report: metric values plus what they rest on (fidelity, provenance of the facts used)."""
        if isinstance(metrics, str):
            metrics = (metrics,)
        out = {}
        for m in metrics:
            self._require(m, pos)
            out[m] = self.REPORT[m](self, pos)
        man = self.d.manifest
        out['units'] = 'Bookshelf units' if man.get('units', '').startswith('Bookshelf') else 'um'
        out['fidelity'] = man.get('fidelity')
        out['facts'] = {f: self.d.facts[f] for f in sorted(set().union(*(METRICS[m][0] for m in metrics)) - {'placement'})
                        if f in self.d.facts}
        return out

    def status(self, show=False):
        """Which metrics the design's facts allow (✅) and what the others need (❌). Returned as text; printed too
        when show (in color on a terminal)."""
        from ..status import OK, NO, styled
        lines = ['Evaluator for %s' % self.d.manifest.get('design')]
        for m, (req, impl) in METRICS.items():
            miss = sorted(req - self.d.present)
            ok = impl and not miss
            note = '' if ok else 'not implemented yet' if not impl else 'needs ' + ', '.join(miss)
            lines.append(('  %s %-20s %s' % (OK if ok else NO, m, note)).rstrip())
        s = '\n'.join(lines)
        if show:
            print(styled(s))
        return s

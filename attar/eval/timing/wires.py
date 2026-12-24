"""The timer's wire model (attar.eval.timing.sta.Timer): OpenROAD's estimate_parasitics trees reduced to the
driver's pi model and the sinks' Elmore delays, batched by tree size (tree_plan, tree_elmore), placement or
global-routing parasitics, and the incremental wire update."""
import numpy as np
import torch

from ... import _d2h
from .. import metrics as M
from . import ir as timing_mod
from .tables import nldm


TREE_BUCKETS = ((2, 2), (3, 3), (4, 4), (5, 8), (9, 16), (17, 32), (33, 64), (65, 128), (129, 256))


TREE_CHUNK = 4_000_000       # D^2 entries per batch (the tree's matrices are (2D)^2)


def tree_plan(ptr, deg, drv_local, chunk=TREE_CHUNK):
    """The placement-independent part of tree_elmore: per degree bucket and chunk, the nets and their pins with the
    driver first (padding: copies of the driver); the nets above the largest bucket. No host sync at run time."""
    dev = deg.device
    has = drv_local >= 0
    buckets, tri = [], []
    for dlo, dhi in TREE_BUCKETS:
        allnets = torch.nonzero(has & (deg >= dlo) & (deg <= dhi)).flatten()
        D = 1 << (dhi - 1).bit_length()                            # a power of two (padding: invalid pins)
        step = max(1, chunk // (D * D))
        k = torch.arange(D, device=dev)
        for c0 in range(0, len(allnets), step):
            nets = allnets[c0:c0 + step]
            dl = drv_local[nets][:, None]
            dg = deg[nets][:, None]
            loc = torch.where(k[None] == 0, dl, torch.where(k[None] <= dl, k[None] - 1, k[None]))
            loc = torch.where(k[None] < dg, loc, dl)
            real = (k[None] < dg).expand(len(nets), D)
            idx = ptr[nets][:, None] + loc
            ri = torch.nonzero(real.flatten()).flatten()           # static: no boolean indexing at run time
            buckets.append((D, nets, idx, real, torch.arange(len(nets), device=dev), idx.flatten()[ri], ri))
            tri.append((idx.contiguous(), real.to(torch.int8).contiguous(), nets.contiguous()))
    big = torch.nonzero(has & (deg > TREE_BUCKETS[-1][1])).flatten()
    plan = {'buckets': buckets, 'tri': tri, 'big': big if len(big) else None}
    if len(big):
        net_of = torch.repeat_interleave(torch.arange(len(deg), device=dev), deg)
        plan['pin_big'] = torch.isin(net_of, big)
        plan['net_of'] = net_of
        plan['drv_pin'] = (ptr[net_of] + drv_local[net_of]).clamp(0, int(ptr[-1]) - 1)
    return plan


SIDE_D = 32                  # tree buckets from this degree run on a side stream (see tree_elmore)


_SIDE = {}


def _side_stream(dev):
    if dev not in _SIDE:
        _SIDE[dev] = torch.cuda.Stream(device=dev)
    return _SIDE[dev]


def tree_elmore(p, plan, n_nets, cap, r, c, length, dbu, rcut=0.0, into=None):
    """Elmore delay from each net's driver to every pin and the driver's pi model, on OpenROAD's estimate-parasitics
    tree (attar.eval.timing.steiner.pd_tree: Prim-Dijkstra alpha 0.3 on nearest neighbors, steinerized; dbu coordinates), each
    branch a pi segment of wire RC r, c per um, every pin behind its via resistance rcut (a scalar, OpenROAD's average
    cut resistance, or per pin (P,): the vias up to the wire's layer), the driver's in series with the whole tree (EstimateParasitics::estimateWireParasiticSteiner, parasiticNodeConnectPins). cap: pin capacitance (P,).
    Nets above the largest bucket: from plan['big_buf'] (their exact trees, filled by Timer._big_update), else lumped
    on length (r x distance x half the net's C).
    cap may hold V variants (P, V) (rise / fall, max / min pin capacitances: OpenSTA reduces per rise / fall and
    min / max). Returns per pin and variant the Elmore delay (P, V) in ps, per net and variant the pi model (E, V, 3)
    near C / R / far C, and per net the tree's wire length in um (length where no tree was built).
    into: (out, pi, tlen) buffers to update in place, only the rows of the plan's nets and pins (Timer.wires
    recomputes the nets that changed with a plan of those); tlen's rows of the plan's nets must hold length."""
    from .steiner import pd_tree
    rc_bucket = None
    if p.is_cuda:
        try:
            from .steiner_triton import rc_bucket
        except Exception:  # noqa: BLE001  (no Triton: the PyTorch reference)
            pass
    dev = p.device
    if cap.dim() == 1:
        cap = cap[:, None]
    V = cap.shape[1]
    if into is None:
        out = torch.zeros(len(p), V, device=dev)
        pi = torch.zeros(n_nets, V, 3, device=dev)
        tlen = length.clone()
    else:
        out, pi, tlen = into
    if rc_bucket is not None:                     # one Triton launch per bucket: tree, moments, pi, scattered outputs
        pc, cc = p.float().contiguous(), cap.float().contiguous()
        rv = (rcut.float() if torch.is_tensor(rcut) else torch.full((len(p),), float(rcut), device=dev)).contiguous()
        # the high-degree buckets (few nets, one long program each) on a side stream, beside the small ones
        cur = torch.cuda.current_stream(dev)
        side = _side_stream(dev)
        side.wait_stream(cur)
        for idx, real, nets in plan['tri']:
            if len(nets):
                with torch.cuda.stream(side if idx.shape[1] >= SIDE_D else cur):
                    rc_bucket(pc, idx, real, cc, nets, out, pi, tlen, 0.3, dbu, r, c, rv)
        cur.wait_stream(side)
    for D, nets, idx, real, _rows, rpins, ri in (plan['buckets'] if rc_bucket is None else ()):
        n = len(nets)
        N = 2 * D
        q = torch.round(p[idx] * dbu)
        xy, parent, alive = pd_tree(q, real)
        hasp = parent >= 0
        par = parent.clamp(min=0)
        el = torch.where(hasp, (xy - torch.gather(xy, 1, par[:, :, None].expand(-1, -1, 2))).abs().sum(-1), torch.zeros_like(xy[..., 0])) / dbu
        tlen[nets] = el.sum(1)
        V = cap.shape[1]
        cp = torch.cat([torch.where(real[:, :, None], cap[idx], torch.zeros_like(cap[idx])), torch.zeros(n, N - D, V, device=dev)], 1)
        # the tree as matrices: parent one-hot Pm (child row -> parent column), ancestor-or-self M by doubling
        Pm = torch.nn.functional.one_hot(par, N).float() * hasp[:, :, None].float()
        M = torch.eye(N, device=dev).expand(n, N, N) + Pm
        reach = 1
        while reach < N:
            M = (torch.bmm(M, M) > 0).float(); reach *= 2
        # point capacitance: half of every incident wire (pi segments); pins behind their vias at their points
        half = c * el / 2
        cw = (half + torch.bmm(Pm.transpose(1, 2), half[:, :, None])[:, :, 0])[:, :, None]   # (n, N, 1)
        cn = cw + cp                                                       # (n, N, V) per pin-cap variant
        Re = (r * el)[:, :, None]                                          # resistance of each point's parent wire
        sub = lambda x: torch.bmm(M.transpose(1, 2), x)                    # subtree sums
        path = lambda x: torch.bmm(M, x)                                   # root-to-point sums
        rv = rcut[idx] if torch.is_tensor(rcut) else torch.full(idx.shape, float(rcut), device=dev)
        rv = torch.cat([torch.where(real, rv, torch.zeros_like(rv)), torch.zeros(n, N - D, device=dev)], 1)[:, :, None]
        rd = rv[:, :1]                                                     # the driver's (slot 0), (n, 1, 1)
        y1 = cn.sum(1)                                                     # (n, V)
        m1 = rd * y1[:, None, :] + path(Re * sub(cn))                      # Elmore at the points
        m1p = m1 + rv * cp                                                 # ... at the pins
        qq = cw * m1 + cp * m1p
        m2 = rd * qq.sum(1, keepdim=True) + path(Re * sub(qq))
        m2p = m2 + rv * cp * m1p
        # the driver's pi model from the driving point admittance moments (O'Brien-Savarino), per variant
        y2 = -qq.sum(1); y3 = (cw * m2 + cp * m2p).sum(1)
        ok = (y3 > 1e-12) & (y2 < -1e-12)
        c2 = torch.where(ok, y2 * y2 / torch.where(ok, y3, torch.ones_like(y3)), torch.zeros_like(y1))
        rr = torch.where(ok, -y3 * y3 / torch.where(ok, y2 ** 3, -torch.ones_like(y2)), torch.zeros_like(y1))
        c2 = torch.minimum(c2, y1)
        pi[nets] = torch.stack([y1 - c2, rr, c2], -1)
        out[rpins] = m1p[:, :D].reshape(n * D, V)[ri]
    if plan['big'] is not None:
        big, net_of = plan['big'], plan['net_of']
        dd = (p - p[plan['drv_pin']]).abs().sum(1)
        ctot = torch.zeros(n_nets, V, device=dev).index_add_(0, net_of, cap) + c * length[:, None]
        pb = plan['pin_big']
        out[pb] = (r * dd[:, None] * ctot[net_of] / 2)[pb]
        pi[big] = torch.stack([ctot[big], torch.zeros_like(ctot[big]), torch.zeros_like(ctot[big])], -1)
    if plan.get('big_buf') is not None:              # large data nets: their exact trees (attar.eval.timing.steiner_big, host)
        nets_b, pins_b, elm_b, pi_b, len_b = plan['big_buf']
        out[pins_b] = elm_b
        pi[nets_b] = pi_b
        tlen[nets_b] = len_b
    return out, pi, tlen


class WiresMixin:
    """The timer's wire model (attar.eval.timing.sta.Timer)."""

    # -- wires ------------------------------------------------------------------------------------------------------
    def _wire_setup(self, locs=None):
        """Placement-independent parts of the wire model: the pins' locations (_pin_setup; locs: given, (_loc_n,
        _loc_ok)), Steiner (RMST) buckets and the tree plan, so that wires() has no host sync (CUDA-graph
        capturable)."""
        from ..evaluator import Evaluator
        ev = self.ev = Evaluator(self.d)
        ev.off = ev.off.clone()                         # the timer's own pin offsets (_pin_setup), updated in place
        if locs is None:
            self._pin_setup()
        else:
            self._loc_n, self._loc_ok = locs
            self._pin_key = None
            self._sync_pins()
        drv = self.__dict__.pop('_net_driver_t', None)       # (on the device already: attar.eval.timing.inplace)
        drv = torch.as_tensor(self.net_driver, device=self.dev) if drv is None else drv
        drv_local = torch.where(drv >= 0, drv - ev.ptr[:-1], torch.full_like(drv, -1))
        self.plan_clk = None
        if self.net_clkrc.any():                    # non-leaf clock nets: their own plan, timed with clock RC
            nc = torch.as_tensor(self.net_clkrc, device=self.dev)
            self.net_clkrc_t = nc
            self._plan_clk_drv = torch.where(nc, drv_local, torch.full_like(drv_local, -1))
            self.plan_clk = tree_plan(ev.ptr, ev.deg, self._plan_clk_drv)
            drv_local = torch.where(nc, torch.full_like(drv_local, -1), drv_local)
        self.plan = tree_plan(ev.ptr, ev.deg, drv_local)
        self._plan_drv = drv_local                  # the drivers the plans were made with (Timer.wires: a plan of
        self._w = None                              # the nets that changed); the last wires and their inputs
        self._big = None
        big = self.plan['big']
        from . import steiner_big
        if (big is not None or self.exact_trees) and steiner_big.available():
            # nets above the GPU buckets: OpenROAD's tree on the host each run (exact), into static buffers; only
            # those that can carry a data arrival (clock nets are ideal, the rest keep the lumped model: unused)
            deg = _d2h.numpy(ev.deg)
            if self.exact_trees:
                bn = np.nonzero((_d2h.numpy(drv_local) >= 0) & (deg >= 2))[0]
            else:
                bn = _d2h.numpy(big)
            if self.dev.type == 'cpu' and self.exact_trees:
                # on the host every net with a driver gets its exact tree here (the C++ port is far faster than the
                # batched PyTorch buckets on a CPU), and the buckets keep none of them
                bn = bn[~self.net_clkrc[bn]]
                dl = drv_local.clone(); dl[torch.as_tensor(bn, device=self.dev, dtype=torch.long)] = -1
                self.plan = tree_plan(ev.ptr, ev.deg, dl)
                self._plan_drv = dl
            else:
                reach = self._reachable()
                bn = bn[reach[self.net_driver[bn]] & ~self.net_clkrc[bn]]      # (clock RC nets: plan_clk)
            big = torch.as_tensor(bn, device=self.dev)
        if big is not None and len(big) and steiner_big.available():
            cnt = ev.deg[big]                                   # their pins (in net order), on the device
            tot = int(cnt.sum())
            start = torch.cumsum(cnt, 0) - cnt
            pins_t = torch.repeat_interleave(ev.ptr[big] - start, cnt, output_size=tot) + \
                torch.arange(tot, device=self.dev)
            self._big = {'nets': bn, 'ptr': np.concatenate([[0], np.cumsum(deg[bn])]), 'drv': drv_local.cpu().numpy()[bn],
                         'cell': ev.cell[pins_t], 'off': ev.off[pins_t], 'pins': pins_t}    # (caps: _big_update)
            self.plan['big_buf'] = (big, pins_t, torch.zeros(tot, 4, device=self.dev),
                                    torch.zeros(len(bn), 4, 3, device=self.dev), torch.zeros(len(bn), device=self.dev))
        elif big is not None and not steiner_big.available():
            self._limit('%d nets above %d pins use a lumped wire model (%s)'
                        % (len(big), TREE_BUCKETS[-1][1], steiner_big.error()))
        self._iclk_pi = None
        if self.net_iclk.any():
            from .drv import SegSum
            ni = torch.as_tensor(self.net_iclk, device=self.dev)
            self.net_iclk_t = ni
            tot = SegSum(self.d.p_net, ev.E)(torch.cat([self.pin_cap, self.pin_cap_min], 1))     # (E, 4)
            self._iclk_pi = torch.stack([tot, torch.zeros_like(tot), torch.zeros_like(tot)], -1)

    def _gr_setup(self):
        """Global-routing parasitics: the networks of the routes (attar.eval.timing.grpar.build), static buffers for their
        reduction (filled on the host before each run, _gr_update), the lumped pin capacitance for unrouted nets."""
        from . import grpar
        rc = self.info.get('rc') or {}
        via_res = self.via_res
        if via_res is None:                          # the cut layers' LEF resistance (routing fact), as OpenROAD falls back to
            cr = (self.d.manifest.get('routing') or {}).get('cut_res')
            via_res = {int(k): v for k, v in cr.items()} if cr else None
        self._gr_rc, self._gr_via = rc, via_res
        self._gr_net = grpar.build(self.d, self.routes, rc, via_res)
        self._gr_sig = grpar.net_signatures(self.d, self.routes)
        E, P = len(self.d.raw['n_ptr']) - 1, len(self.d.raw['p_cell'])
        dev = self.dev
        self._gr_cw64 = self._gr_net['wire_cap'].astype(np.float64)
        self._gr_cw = torch.as_tensor(self._gr_cw64, device=dev, dtype=torch.float32)
        self._gr_elm = torch.zeros(P, 4, device=dev); self._gr_pi = torch.zeros(E, 4, 3, device=dev)
        self._gr_elm64 = None                       # the reduction (float64), per pin and per net: _gr_update
        self._gr_key = None
        self.gr_loops = 0

    def _gr_update(self):
        """Reduce the routes' networks at the pins' present capacitances, into the static buffers."""
        key = self._gr_caps_key()
        if key == self._gr_key:                     # the pin capacitances have not changed since the last reduction
            return
        caps_t = torch.cat([self.pin_cap, self.pin_cap_min], 1)
        self._gr_key = key
        from . import grpar
        if self._gr_net is None:                    # patched by set_routes: the whole network again
            self._gr_net = grpar.build(self.d, self.routes, self._gr_rc, self._gr_via)
            self._gr_cw64 = self._gr_net['wire_cap'].astype(np.float64)
            self._gr_cw.copy_(torch.from_numpy(self._gr_cw64).float())
        caps = caps_t.double().cpu().numpy()
        self._gr_caps = caps
        E = len(self._gr_cw64)
        self._gr_tot = np.zeros((E, caps.shape[1])); np.add.at(self._gr_tot, np.asarray(self.d.p_net.cpu().numpy()), caps)
        elm, pi, _ = grpar.reduce(self._gr_net, np.asarray(self.net_driver), caps)
        self._gr_fill(pi, None)
        self._gr_elm64, self._gr_pi64 = elm, pi
        self._gr_loop = grpar.loop_nets(self._gr_net, len(pi))
        self.gr_loops = int(self._gr_loop.sum())
        self._gr_elm.copy_(torch.from_numpy(elm).float()); self._gr_pi.copy_(torch.from_numpy(pi).float())

    def _gr_caps_key(self):
        """Identifies the pin capacitances (resized() updates them in place: the version counters change)."""
        return (id(self.pin_cap), self.pin_cap._version, id(self.pin_cap_min), self.pin_cap_min._version)

    def _gr_fill(self, pi, nets):
        """Nets without a network (unrouted): their pins' capacitance, lumped (pi rows still NaN; nets: a mask of
        the rows to consider, or None for all)."""
        tot = self._gr_tot
        miss = np.isnan(pi[:, 0, 0])
        if nets is not None:
            miss &= nets
        pi[miss] = np.stack([tot[miss], np.zeros_like(tot[miss]), np.zeros_like(tot[miss])], -1)

    def set_routes(self, routes):
        """Time on other routes of the same netlist: only the nets whose route or pins changed (grpar.net_signatures)
        get their networks built and reduced again; every other net keeps its parasitics, which are bit for bit
        what a new timer on these routes would compute. Returns the number of nets redone."""
        from . import grpar
        if self.parasitics != 'global_routing':
            raise ValueError('set_routes: this timer uses placement parasitics')
        sig = grpar.net_signatures(self.d, routes)
        dirty = sig != self._gr_sig
        self.routes, self._gr_sig = routes, sig
        n = int(dirty.sum())
        if n == 0:
            return 0
        if self._gr_elm64 is None or self._gr_key != self._gr_caps_key():
            self._gr_net, self._gr_key = None, None      # never reduced, or the pin capacitances changed: all again
            return n
        net = grpar.build(self.d, routes, self._gr_rc, self._gr_via, nets=dirty)
        caps = self._gr_caps
        elm, pi, _ = grpar.reduce(net, np.asarray(self.net_driver), caps)
        self._gr_fill(pi, dirty)
        pins = dirty[np.asarray(self.d.p_net.cpu().numpy())]
        self._gr_elm64[pins] = elm[pins]
        self._gr_pi64[dirty] = pi[dirty]
        self._gr_cw64[dirty] = net['wire_cap'][dirty]
        self._gr_loop[dirty] = grpar.loop_nets(net, len(dirty))[dirty]
        self.gr_loops = int(self._gr_loop.sum())
        self._gr_net = None                              # no longer the whole network (_gr_update builds it if needed)
        self._gr_elm.copy_(torch.from_numpy(self._gr_elm64).float())
        self._gr_pi.copy_(torch.from_numpy(self._gr_pi64).float())
        self._gr_cw.copy_(torch.from_numpy(self._gr_cw64).float())
        return n

    def wires_gr(self):
        """Global-routing parasitics (the buffers _gr_update filled): per net the wire capacitance, per net arc the
        Elmore delay (ps). Ideal clock nets as in wires(): lumped pins, no wire."""
        pi, elm_pin, cw = self._gr_pi, self._gr_elm, self._gr_cw
        if self._iclk_pi is not None:
            ni = self.net_iclk_t
            elm_pin = torch.where(ni[self.pin_net][:, None], torch.zeros_like(elm_pin), elm_pin)
            pi = torch.where(ni[:, None, None], self._iclk_pi, pi)
            cw = torch.where(ni, torch.zeros_like(cw), cw)
        self.pi = pi
        return cw, elm_pin[self.n_to]

    def _pin_setup(self):
        """Where estimate_parasitics puts each pin: OpenROAD's dbNetwork::location, dbITerm::getAvgXY, the mean of the
        centers of the pin's LEF rectangles (not the center of their bounding box, the Evaluator's pin offset: they
        differ on pins of several rectangles, most ASAP7 pins), oriented with the cell and truncated to the database
        unit as OpenROAD's int(). From the library chain (attar.eval.timing.ir.pin_locations); pins it does not locate (no
        chain, a bundle without lp_loc) and ports keep the Evaluator's offsets."""
        d = self.d
        loc = timing_mod.pin_locations(d)
        pm = d.raw['p_mpin'].astype(np.int64)
        ok = pm >= 0
        lp = np.full((len(pm), 2), np.nan)
        lp[ok] = loc[pm[ok]]
        ok &= np.isfinite(lp).all(1)
        self._loc_n = torch.as_tensor(np.nan_to_num(lp), dtype=torch.float64, device=self.dev)
        self._loc_ok = torch.as_tensor(ok, device=self.dev)
        self._pin_key = None
        self._sync_pins()

    def _sync_pins(self):
        """The pins' offsets from their cells' lower-left, into ev.off in place (a static input of the CUDA graph):
        again whenever the design's orientations or sizes change (Design.update_orient makes a new pin_off)."""
        d = self.d
        key = (id(d.pin_off), id(d.size))
        if key == self._pin_key:
            return
        self._pin_key = key
        from ...design import _orient_offset
        c = d.p_cell
        w, h = d.size_n[c, 0].double(), d.size_n[c, 1].double()
        o = _orient_offset(d.orient[c], self._loc_n[:, 0], self._loc_n[:, 1], w, h)
        o = torch.floor(o * d.dbu + 1e-3) / d.dbu        # OpenROAD truncates the mean; the cell origin is on the grid
        base = d.size[c] / 2 + d.pin_off                # the Evaluator's (box centers)
        self.ev.off.copy_(torch.where(self._loc_ok[:, None], o.to(base.dtype), base))
        b = getattr(self, '_big', None)
        if b is not None:
            b['off'].copy_(self.ev.off[b['pins']])

    def _reachable(self):
        """Pins a data arrival can reach (structural): from launch arcs, constrained inputs and the input ports a
        path delay exception starts from (set_max_delay -from), over net and combinational arcs, level by level.
        Kept (_reach) until the graph changes (attar.eval.timing.inplace: dropped, or carried to the new pins)."""
        r = self.__dict__.get('_reach')
        if r is not None:
            return r
        g_fr, g_to, seeds = self._g_edges
        dev = self.dev
        T = lambda x: torch.as_tensor(np.asarray(x, np.int64), device=dev)  # noqa: E731
        reach = torch.zeros(self.P, dtype=torch.int32, device=dev)
        reach[T(seeds)] = 1
        reach[T([p for p, _, _ in self.in_delay])] = 1
        reach[T(sorted(getattr(self, 'ex_ports', ())))] = 1
        lev = T(self.level)
        g_fr, g_to = T(g_fr), T(g_to)
        lf = lev[g_fr]
        o = torch.sort(lf, stable=True)[1]
        g_fr, g_to = g_fr[o], g_to[o]
        bounds = torch.searchsorted(lf[o], torch.arange(int(self.level.max(initial=0)) + 2, device=dev)).cpu().tolist()
        for a, b in zip(bounds[:-1], bounds[1:]):
            if b > a:
                reach.scatter_reduce_(0, g_to[a:b], reach[g_fr[a:b]], 'amax')
        self._reach = _d2h.numpy(reach) > 0
        return self._reach

    def _big_update(self, pos, nets=None):
        """The large nets' parasitics at pos, on the host (attar.eval.timing.steiner_big), into plan['big_buf']. nets: a
        mask (E,) of the nets to redo (the others keep theirs); returns the mask of big_buf rows redone."""
        if self._big is None or self.parasitics != 'placement':
            return None
        from . import steiner_big
        b = self._big
        _, _, elm_b, pi_b, len_b = self.plan['big_buf']
        pos = self.d.pos if pos is None else pos
        caps = lambda pins: (_d2h.numpy(torch.cat([self.pin_cap[pins], self.pin_cap_min[pins]], 1)),  # noqa: E731
                             _d2h.numpy(self.pin_rvia[pins]))
        if nets is None:
            q = _d2h.numpy(torch.round((pos[b['cell']] + b['off']) * self.d.dbu))
            cap, rv = caps(b['pins'])
            elm, pi, length = steiner_big.pd_rc(q[:, 0], q[:, 1], b['ptr'], b['drv'], cap, rv, self.r_sig,
                                                self.c_sig, self.d.dbu)
            elm_b.copy_(torch.from_numpy(elm)); pi_b.copy_(torch.from_numpy(pi)); len_b.copy_(torch.from_numpy(length))
            return None
        rows = nets.cpu().numpy()[b['nets']]                 # which big nets
        if not rows.any():
            return rows
        k = np.nonzero(rows)[0]
        cnt = np.diff(b['ptr'])[k]
        pin_rows = np.repeat(b['ptr'][k] - np.concatenate([[0], np.cumsum(cnt)[:-1]]), cnt) + np.arange(int(cnt.sum()))
        pr = torch.as_tensor(pin_rows, device=self.dev)
        q = torch.round((pos[b['cell'][pr]] + b['off'][pr]) * self.d.dbu).cpu().numpy()
        cap, rv = caps(b['pins'][pr])
        elm, pi, length = steiner_big.pd_rc(q[:, 0], q[:, 1], np.concatenate([[0], np.cumsum(cnt)]), b['drv'][k],
                                            cap, rv, self.r_sig, self.c_sig, self.d.dbu)
        kt = torch.as_tensor(k, device=self.dev)
        elm_b[pr] = torch.from_numpy(elm).to(elm_b); pi_b[kt] = torch.from_numpy(pi).to(pi_b)
        len_b[kt] = torch.from_numpy(length).to(len_b)
        return rows

    def steiner(self, p):
        """Wire length of the nets without an estimate-parasitics tree (above the largest bucket, or no driver):
        min(single trunk, star), HPWL up to 3 pins. tree_elmore replaces it on every net it builds a tree for."""
        ev = self.ev
        lo, hi = M.net_bbox(p, ev.net, ev.E)
        s = torch.minimum(M.stt(p, ev.net, ev.deg, ev.ptr, ev.E, lo, hi), M.star(p, ev.net, ev.deg, ev.E))
        L = torch.where(ev.deg <= 3, (hi - lo).sum(1), s)
        return torch.where(ev.deg >= 2, L, torch.zeros_like(L))

    INCREMENTAL_WIRES = 0.3     # wires(): redo only the changed nets while they are at most this fraction of all

    def wires(self, pos=None):
        """Placement parasitics: per net the wire capacitance, per net arc the Elmore delay (ps). Only the nets with a
        pin that moved or changed (capacitance, via resistance: a resize) since the last call are computed again, the
        others keep theirs: each net's tree and reduction are its own, so the result is bit for bit a full one's."""
        p = self.ev._pins(pos)
        L = self.steiner(p)
        caps = torch.cat([self.pin_cap, self.pin_cap_min], 1)            # rise / fall max, rise / fall min
        E = self.ev.E
        w = self._w
        dirty = None
        if w is not None:
            pins = (p != w['p']).any(1) | (caps != w['caps']).any(1) | (self.pin_rvia != w['rv'])
            dirty = torch.zeros(E, dtype=torch.bool, device=self.dev)
            dirty[self.pin_net[pins]] = True
            fd = self.__dict__.pop('_force_dirty', None)    # nets a netlist edit changed (attar.eval.timing.inplace)
            if fd is not None:
                dirty |= fd
            if self._iclk_pi is not None:            # ideal clock nets: their parasitics are not read (below)
                dirty &= ~self.net_iclk_t
            if int(dirty.sum()) > self.INCREMENTAL_WIRES * E:
                dirty = None
        self._wires_dirty = dirty                                        # None: every net (Incremental)
        if dirty is None:                                                # every net
            self._big_update(pos)
            main = tree_elmore(p, self.plan, E, caps, self.r_sig, self.c_sig, L, self.d.dbu, rcut=self.pin_rvia)
            clk = None
            if self.plan_clk is not None:
                clk = tree_elmore(p, self.plan_clk, E, caps, self.r_clk, self.c_clk, L, self.d.dbu,
                                  rcut=self.pin_rvia)
            self._w = w = {'p': p.clone(), 'caps': caps.clone(), 'rv': self.pin_rvia.clone(), 'main': main,
                           'clk': clk}
        elif bool(dirty.any()):                                          # the nets that changed
            rows = self._big_update(pos, dirty)
            for key, drv0, r_, c_ in (('main', self._plan_drv, self.r_sig, self.c_sig),
                                       ('clk', getattr(self, '_plan_clk_drv', None), self.r_clk, self.c_clk)):
                if w[key] is None:
                    continue
                sub = tree_plan(self.ev.ptr, self.ev.deg, torch.where(dirty, drv0, torch.full_like(drv0, -1)))
                w[key][2][dirty] = L[dirty]
                tree_elmore(p, sub, E, caps, r_, c_, L, self.d.dbu, rcut=self.pin_rvia, into=w[key])
                if key == 'main' and rows is not None and rows.any():  # the large nets' host trees again
                    nets_b, pins_b, elm_b, pi_b, len_b = self.plan['big_buf']
                    rk = torch.as_tensor(rows, device=self.dev)
                    pk = rk.repeat_interleave(torch.as_tensor(np.diff(self._big['ptr']), device=self.dev))
                    out, pi_, tl = w['main']
                    out[pins_b[pk]] = elm_b[pk]; pi_[nets_b[rk]] = pi_b[rk]; tl[nets_b[rk]] = len_b[rk]
            w['p'].copy_(p); w['caps'].copy_(caps); w['rv'].copy_(self.pin_rvia)
        elm_pin, pi, L2 = w['main']
        cw = L2 * self.c_sig
        if self.plan_clk is not None:
            e2, pi2, L3 = w['clk']
            nc = self.net_clkrc_t
            elm_pin = torch.where(nc[self.pin_net][:, None], e2, elm_pin)
            pi = torch.where(nc[:, None, None], pi2, pi)
            cw = torch.where(nc, L3 * self.c_clk, cw)
        if self._iclk_pi is not None:                # ideal clock nets: no parasitics (estimate_parasitics skips
            ni = self.net_iclk_t                     # them): the pins' capacitance, lumped, no wire delay
            elm_pin = torch.where(ni[self.pin_net][:, None], torch.zeros_like(elm_pin), elm_pin)
            pi = torch.where(ni[:, None, None], self._iclk_pi, pi)
            cw = torch.where(ni, torch.zeros_like(cw), cw)
        self.pi = pi
        return cw, elm_pin[self.n_to]                                   # (A, 4): Elmore per variant

    def _lookup(self, lib, slot, x, y):
        return nldm(self.t_ix1[lib, slot], self.t_ix2[lib, slot], self.t_val[lib, slot], self.t_n[lib, slot], x, y)

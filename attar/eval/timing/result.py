"""What a timing run returns (attar.eval.timing.sta): TimingResult (slacks, paths, reports, the timer's data for
research code), TimingData and CriticalPaths."""
import sys

import numpy as np
import torch

from . import ir as timing_mod
from .tables import INF, nldm


# the version of the timer's data for research code (TimingResult.graph, library, arrivals, parasitics, required;
# TimingData.version): raised when a field changes meaning or shape, so code built on it can check what it reads
TIMING_DATA_VERSION = 1


class TimingData:
    """A read-only bundle of the timer's data (TimingResult.graph, library, arrivals, parasitics, required):
    attributes, copies of the timer's tensors (changing them changes nothing in the timer); version:
    TIMING_DATA_VERSION."""

    def __init__(self, what, **fields):
        self._what = what
        self.version = TIMING_DATA_VERSION
        self.__dict__.update(fields)

    def __repr__(self):
        def show(v):
            if torch.is_tensor(v):
                return '%s %s' % (tuple(v.shape), str(v.dtype).replace('torch.', ''))
            if isinstance(v, (list, tuple)):
                return '%d items' % len(v)
            return type(v).__name__ if callable(v) else repr(v)
        return '<%s: %s>' % (self._what, ', '.join('%s %s' % (k, show(v)) for k, v in self.__dict__.items()
                                                   if not k.startswith('_')))


class TimingResult:
    """Per-endpoint setup / hold slack (ps; inf where not constrained) and their summaries; per-pin and per-net
    setup slack on demand (pin_slack, net_slack); the timer's graph, library tables, arrivals and wire parasitics
    (graph, library, arrivals, parasitics, trees), read only, for research code built on the timer."""

    def __init__(self, timer, setup, hold):
        self._timer = timer
        self._gen = timer.__dict__.get('_gen', 0)
        self.setup, self.hold = setup, hold
        self._pin_slack = None
        ep = torch.isfinite(setup)
        self.endpoints = torch.nonzero(ep).flatten()
        s = setup[ep]
        self.wns = float(min(0.0, s.min().item())) if len(s) else 0.0
        self.worst_slack = float(s.min().item()) if len(s) else INF
        self.tns = float(s.clamp(max=0).sum().item())
        self.violations = int((s < 0).sum().item())
        h = hold[torch.isfinite(hold)]
        self.whs = float(min(0.0, h.min().item())) if len(h) else 0.0
        self.ths = float(h.clamp(max=0).sum().item())
        self.hold_violations = int((h < 0).sum().item())

    @property
    def timer(self):
        """The Timer of this result; an error once the netlist was edited since (its pins are numbered anew)."""
        T = self._timer
        if T.__dict__.get('_gen', 0) != self._gen:
            raise RuntimeError('this timing result is stale: the netlist was edited since; time the design again '
                               '(d.timing())')
        return T

    def pin_slack(self):
        """Setup slack of every pin (P,), ps; inf where no constrained path passes: the worst path through the pin,
        required time less arrival, as OpenSTA's pin slack (max analysis). An endpoint's is its setup slack (a latch
        D pin: also the paths through it); the pins of the worst path have the WNS. With propagated clocks these do
        not remove the clock reconvergence pessimism (the endpoints' setup slacks do: attar.eval.timing.crpr), so a pin's
        can be below its endpoints' by up to the credit. Computed on the first call
        (Timer.required: one batched delay evaluation, then index reductions back through the levels); valid for the
        last run of this result's timer, as path()."""
        if self._pin_slack is None:
            T = self.timer
            r, through = T.required()
            s = torch.minimum((r - T.amax.reshape(T.P * 2, -1)).amin(1), through)
            self._pin_slack = s.view(T.P, 2).amin(1)
        return self._pin_slack

    def net_slack(self):
        """Setup slack of every net (E,), ps; inf where unconstrained: the worst slack of its pins, as OpenSTA's
        Sta::netSlack, by which OpenROAD's timing-driven placement weights nets."""
        s = self.pin_slack()
        d = self.timer.d
        return torch.full((len(d.n_ptr) - 1,), INF, device=s.device).scatter_reduce_(0, d.p_net, s, 'amin')

    def drv(self):
        """The electrical design rules of this run: max slew, capacitance and fanout per pin, as OpenSTA's
        report_check_types (attar.eval.timing.drv.DrvResult)."""
        from .drv import check
        return check(self)

    @property
    def limitations(self):
        """The known gaps that affect this timing (a list of str, empty when none): SDC commands not applied, pin
        latencies not modeled, nets with a lumped wire model, a benchmark's Early library not read (hold checks on Late
        delays). Each but the last was also warned when the timer was built."""
        return list(self._timer.__dict__.get('limitations', []))

    def summary(self):
        """WNS / TNS / worst slack / violations / endpoints (setup), WHS / THS / violations (hold), and exact: False
        when a known gap of the timer or of the design's timing inputs affects these numbers (the reasons:
        limitations)."""
        return {'wns': self.wns, 'tns': self.tns, 'worst_slack': self.worst_slack, 'setup_violations': self.violations,
                'endpoints': int(len(self.endpoints)), 'whs': self.whs, 'ths': self.ths, 'hold_violations': self.hold_violations,
                'exact': not self.limitations}

    def report(self, endpoints=10, path=True, file=None):
        """Print (and return) a timing summary: WNS, TNS, violations, hold, the worst endpoints and the worst path.
        file: where to print (default stdout). Returns summary() plus 'worst_endpoints' and 'worst_path'."""
        out = file or sys.stdout
        sm = self.summary()
        name = self.timer.d.manifest.get('design', '')
        print('Timing of %s (%s clocks, parasitics: %s)'
              % (name, ', '.join(self.timer.clock_names) or 'no',
                 'placement estimate' if self.timer.parasitics == 'placement' else 'global routes'), file=out)
        for x in self.limitations:
            print('  not exact: %s' % x, file=out)
        print('  setup: WNS %.2f ps, TNS %.2f ps, %d of %d endpoints violated (worst slack %.2f ps)'
              % (sm['wns'], sm['tns'], sm['setup_violations'], sm['endpoints'], sm['worst_slack']), file=out)
        print('  hold:  WHS %.2f ps, THS %.2f ps, %d violated' % (sm['whs'], sm['ths'], sm['hold_violations']), file=out)
        worst = []
        if endpoints:
            v, i = torch.sort(self.setup)
            k = int(torch.isfinite(v).sum())
            for p in i[:min(endpoints, k)].tolist():
                worst.append((self._pin_name(p), float(self.setup[p]), float(self.hold[p])))
            print('  worst endpoints (setup slack, hold slack):', file=out)
            for nm, a, b in worst:
                print('    %-50s %9.2f %9.2f' % (nm, a, b), file=out)
        pth = self.path() if path and sm['endpoints'] else []
        if pth:
            print('  worst path (arrival, slew ps):', file=out)
            for nm, rf, a, sl in pth:
                print('    %9.2f %7.2f %s %s' % (a, sl, '^' if rf == 'r' else 'v', nm), file=out)
        sm.update({'worst_endpoints': worst, 'worst_path': pth})
        return sm

    def _pin_name(self, p):
        return self.timer.d.pin_names([int(p)])[0]

    def pin_names(self, pins):
        """Pin indices -> names ('instance/PIN' or a port, as OpenSTA prints them; Design.pin_names)."""
        return self.timer.d.pin_names(pins)

    def path(self, endpoint=None):
        """The worst path into an endpoint (default: the worst setup endpoint), as critical_paths picks it (the worst
        transition and tag, back through the latest arrivals). Returns [(pin, 'r'|'f', arrival ps, slew ps)],
        startpoint first. Valid for the last run of this result's timer."""
        T = self.timer
        if endpoint is None:
            p = int(torch.argmin(self.setup).item())
        elif isinstance(endpoint, str):
            p = next(q for q in self.endpoints.tolist() if self._pin_name(q) == endpoint)
        else:
            p = int(endpoint)
        cp = self.critical_paths([p])
        sm = T.smax.reshape(-1)[cp.rows].tolist()
        return [(nm, rf, a, s_) for (nm, rf, a), s_ in zip(cp.report(0), sm)]

    def clock_arrivals(self):
        """{register clock pin name: (arrival max rise, max fall, min rise, min fall, slew max rise, max fall,
        min rise, min fall)} (ps): a propagated clock's arrival at the pin (the latest / earliest over its tags,
        OpenSTA's arrival_max_rise ...), an ideal clock's edge plus its latency (the pin's own set_clock_latency where
        one replaces the clock's) with the clock's set_clock_transition, as the timer launches and captures with them."""
        T = self.timer
        pins = torch.unique(T.k_fr) if len(T.k_lib) else torch.zeros(0, dtype=torch.long, device=T.dev)
        ax, an = T.amax[pins].amax(2), T.amin[pins].amin(2)
        sx, sn = T.smax[pins].clone(), T.smin[pins].clone()
        if len(pins) and len(T.clocks):
            ck = torch.as_tensor(T.clk_of, device=T.dev)[pins]
            par = torch.as_tensor(T.par, device=T.dev)[pins]
            ideal = (ck >= 0) & ~torch.as_tensor(T.prop_clk, device=T.dev)[ck.clamp(min=0)]
            c = ck.clamp(min=0)
            lat = T.lat[c]
            pl = T.__dict__.get('_ideal_pin_lat')                   # an ideal clock's pin latency, where modeled
            if pl is not None:
                lat = torch.where(torch.isfinite(pl[pins]), pl[pins], lat)
            rf = torch.arange(2, device=T.dev)
            t = T.wf[c[:, None], rf[None] ^ par[:, None]] + lat[:, None]     # the pin's rise / fall: the edge it sees
            tr = T.ctr[c]
            m = ideal[:, None]
            ax, an = torch.where(m, t, ax), torch.where(m, t, an)
            sx, sn = torch.where(m, tr, sx), torch.where(m, tr, sn)
        names = self.timer.d.pin_names(pins)
        v = torch.cat([ax, an, sx, sn], 1).tolist()
        return {nm: tuple(x) for nm, x in zip(names, v)}

    def critical_paths(self, endpoints=None, violating=True, max_paths=None):
        """The worst path into each of many endpoints at once (batched on the timer's device): endpoints (pin
        indices; default: every constrained endpoint, only the violating ones when violating), the worst max_paths of
        them when given. As OpenSTA's report_checks -path_delay max picks it: at the endpoint the transition and tag
        (launch clock edge) of the worst setup slack, then back through the latest arrivals in that tag. Not modeled:
        clock reconvergence pessimism removal in the choice (with propagated clocks OpenSTA may report another
        launching register whose path has a larger CRPR credit). Returns a CriticalPaths, worst first."""
        T = self.timer
        dev, P, NT = T.dev, T.P, T.NT
        ep = self.endpoints if endpoints is None else torch.as_tensor(endpoints, device=dev, dtype=torch.long)
        sl = self.setup[ep]
        if endpoints is None and violating:
            ep, sl = ep[sl < 0], sl[sl < 0]
        o = torch.argsort(sl, stable=True)
        if max_paths is not None:
            o = o[:max_paths]
        ep, sl = ep[o], sl[o]
        A = T.amax.reshape(P * 2, NT)
        req = torch.full((P * 2, NT), INF, device=dev)
        for rows, rq, _ in T._setup_required():
            req.index_reduce_(0, rows, torch.where(torch.isnan(rq), INF, rq), 'amin')
        both = (ep[:, None] * 2 + torch.arange(2, device=dev)).flatten()          # (E * 2,): rise, fall
        slk = torch.where(torch.isfinite(A[both]) & torch.isfinite(req[both]), req[both] - A[both],
                          torch.full_like(A[both], INF)).reshape(len(ep), 2 * NT)
        late = torch.where(torch.isfinite(A[both]), A[both], torch.full_like(A[both], -INF)).reshape(len(ep), 2 * NT)
        k = torch.where(torch.isfinite(slk).any(1), torch.argmin(slk, 1), torch.argmax(late, 1))  # (unconstrained:
        node = (ep * 2 + k // NT) * NT + k % NT                                                   # the latest)
        prev, wire = T.path_prev()
        par = (prev * NT + torch.arange(NT, device=dev, dtype=prev.dtype)).flatten()   # (int32: P * 2 * NT < 2^31)
        par = torch.where(prev.flatten() >= 0, par, torch.full_like(par, -1))
        del prev
        # walk back twice: the lengths, then each path written from its end
        n = torch.zeros(len(ep), device=dev, dtype=torch.long)
        cur = node.clone()
        while len(cur):
            for _ in range(32):
                live = cur >= 0
                n += live.long()
                cur = torch.where(live, par[cur.clamp(min=0)].long(), cur)
            if not bool((cur >= 0).any()):
                break
        ptr = torch.zeros(len(ep) + 1, device=dev, dtype=torch.long)
        ptr[1:] = torch.cumsum(n, 0)
        nodes = torch.empty(int(ptr[-1]), device=dev, dtype=torch.long)
        cur, at = node.clone(), ptr[1:] - 1
        for _ in range(int(n.max()) if len(ep) else 0):
            live = cur >= 0
            nodes[at[live]] = cur[live]
            at = at - live.long()
            cur = torch.where(live, par[cur.clamp(min=0)].long(), cur)
        rows = nodes // NT
        return CriticalPaths(self, ep, sl, ptr, rows, A.reshape(-1)[nodes], wire[rows], nodes % NT)

    # -- the timer's data, read only ---------------------------------------------------------------------------------
    def graph(self):
        """The timing graph (copies on the timer's device; pins are the design's pin indices, nets its nets). Fields:
          level (P,)              each pin's level over net and combinational arcs (Kahn; the search runs level by level)
          net_driver (E,)         each net's driver pin, -1 where it has none (or several)
          n_from, n_to, n_net     net arcs (A_n,): driver pin -> sink pin, and the net
          c_from, c_to, c_lib     cell arcs (A_c,) of the delay calculation: combinational, and the launch arcs of
                                  propagated clocks; c_lib the arc's Liberty arc (library())
          c_type, c_sense         its timing type and the sense the search uses (ir.T_*, ir.S_*; a constant input
                                  narrows the Liberty sense, c_sense_lib)
          c_searched              False where the arc only sets slews (ideal clock network, constants, a data pin into
                                  a propagated clock network, latch D -> Q)
          l_from, l_to, l_lib, l_type, l_sense   launch arcs under ideal clocks: register clock pin -> output
          k_from, k_to, k_lib, k_type            setup / hold checks: register clock pin -> data pin
          launch_arc, launch_rf   the launches under ideal clocks, one per launch arc (index into l_*) and output
                                  transition with a table
          launch_tag, launch_time, launch_slew
                                  its tag (below), the time it launches at (the clock edge plus the clock's or the
                                  pin's latency, ps) and the clock pin's slew (the clock's set_clock_transition)
          tag_clock, tag_edge, tag_time (NT,)
                                  arrivals are kept per launch tag (arrivals(per_tag=True), endpoint_required()): the
                                  tag's clock (index into clock_names) and edge (0: the waveform's rise, 1: its fall),
                                  -1 for the tags of path delay exceptions; the edge's time (ps)
          n_loop (A_n,)           net arcs OpenSTA's levelization disables to break combinational loops (not searched;
                                  they still load their net)
          loop_from, loop_to, loop_lib   the cell arcs it disables (not among c_*)
          latch_arcs, latch_enable       the clocked latch D -> Q arcs (indices into c_*; not searched as plain arcs:
                                  data arriving while the latch is open passes, borrowing time, as OpenSTA's latches)
                                  and their enable pins
          clock_of (P,)           the clock (index into clock_names) whose network reaches the pin, -1 none
          clock_names, endpoints  the clocks; this result's constrained setup endpoints (pins)
          version                 TIMING_DATA_VERSION"""
        T = self.timer
        dev = T.dev
        t = lambda x: torch.as_tensor(np.asarray(x), device=dev).clone()  # noqa: E731
        i64 = lambda x: torch.as_tensor(np.asarray(x, np.int64), device=dev)  # noqa: E731
        C, NT = len(T.clock_names), T.NT
        tag_clock = torch.full((NT,), -1, dtype=torch.long, device=dev); tag_edge = tag_clock.clone()
        tag_clock[:2 * C] = torch.arange(2 * C, device=dev) // 2; tag_edge[:2 * C] = torch.arange(2 * C, device=dev) % 2
        if T.lc is not None:
            _, _, orf, tag, t0, cks = T.lc
            launch = dict(launch_arc=i64(T._lc_src), launch_rf=orf.clone(), launch_tag=tag.clone(),
                          launch_time=t0.clone(), launch_slew=cks.clone())
        else:
            z = torch.zeros(0, dtype=torch.long, device=dev)
            launch = dict(launch_arc=z, launch_rf=z.clone(), launch_tag=z.clone(),
                          launch_time=torch.zeros(0, device=dev), launch_slew=torch.zeros(0, device=dev))
        lib_id, a_fr, a_to = T._arcs_all[0], T._arcs_all[1], T._arcs_all[2]
        la, ln = T.loop_edges
        n_loop = torch.zeros(len(T.n_fr), dtype=torch.bool, device=dev); n_loop[i64(ln)] = True
        return TimingData('TimingGraph', level=t(T.level), net_driver=t(T.net_driver),
                          n_from=T.n_fr.clone(), n_to=T.n_to.clone(), n_net=T.n_net.clone(),
                          c_from=T.c_fr.clone(), c_to=T.c_to.clone(), c_lib=T.c_lib.clone(), c_type=T.c_type.clone(),
                          c_sense=T.c_sense.clone(), c_sense_lib=T.c_sense_lib.clone(), c_searched=T.c_arr.clone(),
                          l_from=T.l_fr.clone(), l_to=T.l_to.clone(), l_lib=T.l_lib.clone(), l_type=T.l_type.clone(),
                          l_sense=T.l_sense.clone(),
                          k_from=T.k_fr.clone(), k_to=T.k_to.clone(), k_lib=T.k_lib.clone(), k_type=T.k_type.clone(),
                          **launch, tag_clock=tag_clock, tag_edge=tag_edge, tag_time=T.launch_t.clone(),
                          n_loop=n_loop, loop_from=i64(a_fr[la]), loop_to=i64(a_to[la]), loop_lib=i64(lib_id[la]),
                          latch_arcs=i64(T._lq_sel), latch_enable=i64(T._lq_en),
                          clock_of=t(T.clk_of), clock_names=list(T.clock_names), endpoints=self.endpoints.clone())

    def library(self):
        """The cell library the timer looks up (copies). Per Liberty arc a (graph()'s c_lib, l_lib, k_lib):
          master (A,)             the arc's master (d.names['masters'])
          from_pin, to_pin (A,)   its related and output (or constrained) pin, as master pin indices (d.raw['m_pin_ptr']
                                  ranges; names in d.names['master_pins'])
          type, sense (A,)        ir.T_*, ir.S_*
          ix1, ix2 (A, 4, K), val (A, 4, K, K), n (A, 4, 2)
                                  NLDM tables padded to K x K, n the real sizes (0: no table); slots of a delay arc
                                  cell_rise, cell_fall, rise_transition, fall_transition on (input slew ps, load fF),
                                  of a check rise_constraint, fall_constraint on (constrained, related pin transition);
                                  values in ps (ir.DELAY_SLOTS, ir.CHECK_SLOTS)
          pin_cap (P, 4)          every pin's capacitance (fF): rise and fall for the max analysis, rise and fall for
                                  the min analysis (set_load for output ports)
          lookup(a, slot, x, y)   the timer's lookup of arcs a (tensor) in slot at x, y (bilinear, linear
                                  extrapolation outside, OpenSTA's rule)
          min_offset              0, or with an Early library for the min analysis (hold, earliest arrivals) A: the
                                  tables have 2A rows, Liberty arc a's Early tables at a + A (same arcs, same order)"""
        T = self.timer
        tt, _, _ = timing_mod.arrays(T.d)
        dev = T.dev
        t = lambda x: torch.as_tensor(np.asarray(x).astype(np.int64), device=dev)  # noqa: E731
        ix1, ix2, val, tn = T.t_ix1.clone(), T.t_ix2.clone(), T.t_val.clone(), T.t_n.clone()

        def lookup(a, slot, x, y):
            a = torch.as_tensor(a, device=dev, dtype=torch.long)
            return nldm(ix1[a, slot], ix2[a, slot], val[a, slot], tn[a, slot], x, y)
        return TimingData('TimingLibrary', master=t(tt['a_master']), from_pin=t(tt['a_from']), to_pin=t(tt['a_to']),
                          type=t(tt['a_type']), sense=t(tt['a_sense']), ix1=ix1, ix2=ix2, val=val, n=tn,
                          pin_cap=torch.cat([T.pin_cap, T.pin_cap_min], 1).clone(), lookup=lookup,
                          min_offset=T.lmin)

    def arrivals(self, per_tag=False):
        """The arrival times and slews of the last run of this result's timer, as path() (copies, ps; per pin,
        transition rise / fall):
          max, min (P, 2)         the latest / earliest arrival over the launch tags (-inf / inf: none arrives);
                                  per_tag: (P, 2, NT), per launch tag (graph()'s tag_clock, tag_edge)
          slew_max, slew_min (P, 2)
          load, load_min (P, 2)   a driver pin's total load (wire and sink pins, fF; max / min pin capacitances),
                                  0 on other pins"""
        T = self.timer
        mx, mn = (T.amax.clone(), T.amin.clone()) if per_tag else (T.amax.amax(2).clone(), T.amin.amin(2).clone())
        return TimingData('Arrivals', max=mx, min=mn, slew_max=T.smax.clone(),
                          slew_min=T.smin.clone(), load=T.load.clone(), load_min=T.load_min.clone())

    def endpoint_required(self):
        """The setup checks of the last run of this result's timer (copies, ps), one row per check and data transition:
          pin, rf (R,)            the endpoint (a register data pin, an output port, a latch D pin) and its transition
          required (R, NT)        the required time per launch tag (graph()'s tag_clock, tag_edge; inf where the
                                  check does not apply to the tag): the capture edge, the capture clock's latency or
                                  arrival, less the setup time from the data and clock slews and the uncertainty;
                                  an output delay; a path delay exception's value (its own tag); a latch's, with
                                  time borrowing
          arrival (R, NT)         the latest arrival there per tag
          slack (R,)              min over tags of required - arrival (inf: unconstrained). With propagated clocks
                                  this is before the clock reconvergence pessimism removal; the result's setup slack
                                  (per pin, the min over its rows) is after it.
        A pin can have several rows (a register check and a path delay exception)."""
        T = self.timer
        rows, req = [], []
        for r, q, _ in T._setup_required():
            rows.append(r); req.append(q)
        if rows:
            rows, req = torch.cat(rows), torch.cat(req)
        else:
            rows = torch.zeros(0, dtype=torch.long, device=T.dev); req = torch.zeros(0, T.NT, device=T.dev)
        arr = T.amax.reshape(T.P * 2, -1)[rows]
        v = req - arr
        v = torch.where(torch.isnan(v) | ~torch.isfinite(v), torch.full_like(v, INF), v)
        return TimingData('EndpointRequired', pin=rows // 2, rf=rows % 2, required=req.clone(), arrival=arr.clone(),
                          slack=v.amin(1) if len(v) else torch.zeros(0, device=T.dev))

    def stages(self):
        """The level schedule of the last run of this result's timer, with the delays it computed (copies, ps). The
        search runs stage by stage: the launch arcs of ideal clocks first (if any), then one stage per level that has
        cell arcs. A stage evaluates its cell arcs (gate delay and driver slew, OpenSTA's delay calculation at the
        driver's load and input slew), then the wire arcs leaving their output pins (wire delay and load slew).
        Returns a TimingData with
          stages                  the stages in run order, each a TimingData:
            level                 the level of its arcs' output pins (graph().level); -1 for the launch stage
            launch                True for the launch stage
            arc (N,)              each entry's arc: an index into graph()'s l_* (launch stage) or c_* (others)
            lib, from_pin, to_pin (N,)   its Liberty arc (library()), input pin (the launch stage: the register clock
                                  pin) and output pin
            from_rf, to_rf (N,)   the input and output transitions (0 rise, 1 fall; launch stage: from_rf -1)
            searched (N,)         False where the entry only sets the output slew (graph()'s c_searched, and the
                                  transitions the sense allows)
            latch (N,)            clocked latch D -> Q entries: their arrival is the latch's (time borrowing), not
                                  the input pin's arrival plus the delay, and their loads get no wire delay
            tag, time, in_slew (N,)      launch stage only (None elsewhere): the launch tag, the time it launches at
                                  and the clock pin's slew (graph()'s launch_tag, launch_time, launch_slew)
            delay_max, delay_min (N,)    the gate delay of each entry (max and min analysis)
            load_entry, net_arc, sink (M,)   the wire arcs leaving the stage: per entry, every load of its output pin;
                                  the entry (index into this stage's N), the net arc (graph()'s n_*), the load pin
            wire_max, wire_min (M,)      the wire delay of each, after this entry's driver slew
          port_net_arcs           the net arcs driven by input ports (graph()'s n_*): no stage; a port's arrival and
                                  slew come from the constraints, its loads' arrivals add the wire delay
        How arrivals follow (arrivals(per_tag=True).max, per pin, transition and launch tag): an output pin's is the
        max over its searched, non-latch entries of the input pin's arrival plus delay_max (launch stage: time plus
        delay_max, in its tag); a load's is its driver's plus the wire delay, where OpenSTA keeps one wire delay per
        load and transition, the largest over the driver's entries. Before each stage the timer also sets the
        arrivals of pins with a set_clock_latency on them and of latch outputs; those are in arrivals(), not here."""
        T = self.timer
        rec = getattr(T, '_rec', None)
        if rec is None:
            raise RuntimeError('stages(): this result\'s timer has no delays of a run')
        dev = T.dev
        c = lambda x: x.clone()  # noqa: E731
        i64 = lambda x: torch.as_tensor(np.asarray(x, np.int64), device=dev)  # noqa: E731
        out = []
        if T.lc is not None:
            lib, to, orf, tag, t0, cks = T.lc
            ea, en = T.lc_ex
            src = i64(T._lc_src)
            out.append(dict(level=-1, launch=True, arc=src, lib=c(lib), from_pin=T.l_fr[src].clone(), to_pin=c(to),
                            from_rf=torch.full_like(orf, -1), to_rf=c(orf),
                            searched=torch.ones(len(lib), dtype=torch.bool, device=dev),
                            latch=torch.zeros(len(lib), dtype=torch.bool, device=dev),
                            tag=c(tag), time=c(t0), in_slew=c(cks), load_entry=c(ea), net_arc=c(en), sink=T.n_to[en]))
        for k, (cb, src) in enumerate(zip(T.cb_lev, T._cb_src)):
            if cb is None:
                continue
            lib, f, t_, orf, irf, ea, en, _ = cb
            _, arr, nol = T._cb_fwd[k]
            out.append(dict(level=k, launch=False, arc=i64(src), lib=c(lib), from_pin=c(f), to_pin=c(t_),
                            from_rf=c(irf), to_rf=c(orf), searched=c(arr), latch=c(nol), tag=None, time=None,
                            in_slew=None, load_entry=c(ea), net_arc=c(en), sink=T.n_to[en]))
        if len(rec) != len(out):
            raise RuntimeError('stages(): the delays of the last run do not match its levels')
        st = []
        for s, (dmax, wx, dmin, wn) in zip(out, rec):
            st.append(TimingData('TimingStage', **s, delay_max=dmax.float().clone(), delay_min=dmin.float().clone(),
                                 wire_max=wx.float().clone(), wire_min=wn.float().clone()))
        return TimingData('TimingStages', stages=st, port_net_arcs=c(T.pa))

    def parasitics(self):
        """The wire parasitics of the last run of this result's timer (copies). Variants v are the pin capacitances
        the reduction used: rise, fall (max analysis), rise, fall (min analysis), as OpenSTA reduces per transition.
          kind                    'placement' (estimate_parasitics -placement) or 'global_routing'
          wire_cap (E,)           each net's wire capacitance (fF; 0 on ideal clock nets)
          pi (E, 4, 3)            each net's driver pi model per variant: near C (fF), R (kohm), far C (fF)
          elmore (A_n, 4)         each net arc's (graph() n_from -> n_to) Elmore delay per variant (ps), from the
                                  driver through the wire and the sink's via
          pin_xy (P, 2)           where the parasitics put each pin (um): OpenROAD's location (the mean of its LEF
                                  rectangles' centers) at the run's placement"""
        T = self.timer
        cw = T._cw if T._cw is not None else torch.zeros(len(T.d.n_ptr) - 1, device=T.dev)
        pi = T.pi if T.pi is not None else torch.zeros(len(cw), 4, 3, device=T.dev)
        return TimingData('Parasitics', kind=T.parasitics, wire_cap=cw.clone(), pi=pi.clone(), elmore=T._elm.clone(),
                          pin_xy=T.ev._pins(T._last_pos).clone())

    def trees(self, nets=None):
        """The Steiner trees of the placement parasitics at the run's pin locations (parasitics().pin_xy): OpenROAD's
        estimate_parasitics tree (Prim-Dijkstra, alpha 0.3, steinerized; attar.eval.timing.steiner_big), rooted at the
        driver, as the timer reduces it on every net that can carry a data arrival. nets: which (default: every net
        with a driver and two pins or more). Returns (edges (K, 4) um as x0, y0, x1, y1, each edge's first point
        nearer the driver; net (K,)), tensors on the timer's device."""
        T = self.timer
        if T.parasitics != 'placement':
            raise ValueError('trees(): the timer uses global-routing parasitics; its wires are the routes')
        from . import steiner_big
        if not steiner_big.available():
            raise RuntimeError('attar.eval.timing.steiner_big unavailable: %s' % steiner_big.error())
        d = T.d
        ptr = d.n_ptr.cpu().numpy().astype(np.int64)
        deg = ptr[1:] - ptr[:-1]
        drv = np.asarray(T.net_driver)
        if nets is None:
            nets = np.nonzero((drv >= 0) & (deg >= 2))[0]
        else:
            nets = np.asarray(torch.as_tensor(nets).cpu(), np.int64)
            nets = nets[(drv[nets] >= 0) & (deg[nets] >= 2)]
        cnt = deg[nets]
        pins = np.repeat(ptr[nets] - np.concatenate([[0], np.cumsum(cnt)[:-1]]), cnt) + np.arange(int(cnt.sum()))
        q = torch.round(T.ev._pins(T._last_pos) * d.dbu).cpu().numpy()[pins]
        sub = np.concatenate([[0], np.cumsum(cnt)]).astype(np.int64)
        e, k = steiner_big.pd_edges(q[:, 0], q[:, 1], sub, alpha=0.3, drv=drv[nets] - ptr[nets])
        return (torch.as_tensor(e.astype(np.float64) / d.dbu, device=T.dev, dtype=torch.float32),
                torch.as_tensor(nets[k], device=T.dev))

    def endpoint_slacks(self, names=True):
        """{endpoint name ('inst/PIN' or port): (setup slack, hold slack)}."""
        d = self.timer.d
        n = d.names
        cells, mp = n['cells'], [x for ps in n['master_pins'] for x in ps]
        p_mpin = d.raw['p_mpin']
        out = {}
        for p in self.endpoints.tolist():
            c = int(self.timer.p_cell_np[p])
            nm = (cells[c] if p_mpin[p] < 0 else '%s/%s' % (cells[c], mp[p_mpin[p]])).replace('\\', '')
            out[nm] = (float(self.setup[p]), float(self.hold[p]))
        return out


class CriticalPaths:
    """Paths of TimingResult.critical_paths, in CSR form: path k is rows[ptr[k]:ptr[k + 1]], startpoint first, each row
    a pin transition (pin * 2 + 0 rise / 1 fall) with its arrival (ps) in the path's tag; wire[i]: the step into row
    i is a net (driver pin -> sink pin), else a cell arc (input -> output). endpoint / slack (setup, ps) per path,
    worst first."""

    def __init__(self, result, endpoint, slack, ptr, rows, arrival, wire, tag):
        self.result = result
        self.endpoint, self.slack, self.ptr, self.rows, self.arrival, self.wire, self.tag = \
            endpoint, slack, ptr, rows, arrival, wire, tag
        self.pin = rows // 2
        self.rf = rows % 2

    def __len__(self):
        return len(self.endpoint)

    def path_of(self):
        """(N,) the path index of every row."""
        return torch.repeat_interleave(torch.arange(len(self), device=self.ptr.device), self.ptr[1:] - self.ptr[:-1])

    def pin_count(self):
        """(P,) how many of the paths pass through each pin."""
        P = self.result.timer.P
        k = self.path_of()
        key = torch.unique(k * P + self.pin)                         # once per path and pin
        return torch.bincount(key % P, minlength=P)

    def edges(self):
        """The steps of the paths: (from pin, to pin, is a wire, path index), (M,) each: consecutive rows."""
        k = self.path_of()
        if len(k) < 2:
            z = torch.zeros(0, dtype=torch.long, device=self.ptr.device)
            return z, z, z.bool(), z
        same = k[1:] == k[:-1]
        return self.pin[:-1][same], self.pin[1:][same], self.wire[1:][same], k[1:][same]

    def report(self, k=0):
        """Path k as [(pin name, 'r'|'f', arrival ps)], startpoint first (as TimingResult.path)."""
        a, b = int(self.ptr[k]), int(self.ptr[k + 1])
        name = self.result._pin_name
        return [(name(int(p)), 'rf'[int(r)], float(t)) for p, r, t in
                zip(self.pin[a:b].tolist(), self.rf[a:b].tolist(), self.arrival[a:b].tolist())]

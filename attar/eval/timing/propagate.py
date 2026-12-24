"""The timer's full run (attar.eval.timing.sta.Timer): arrivals and slews level by level, the checks, required
times and the path walk."""
import numpy as np
import torch

from .tables import INF, arc_eval, load_eval


class PropagateMixin:
    """The timer's full run, checks and required times (attar.eval.timing.sta.Timer)."""

    def _run_core(self, pos):
        dev, P, NT = self.dev, self.P, self.NT
        if self.parasitics == 'global_routing':
            cw, elm = self.wires_gr()
        elif self.use_graph:                                  # run() filled them (the graph reads static buffers)
            cw, elm = self._ws[0], self._ws[1]; self.pi = self._ws[2]
        else:
            cw, elm = self.wires(pos)
        if elm is None:
            elm = torch.zeros(len(self.n_fr), 4, device=dev)
        self._elm = elm                                       # the run's wire delays, for required()
        self._cw = cw                                         # the run's wire capacitance per net (parasitics())
        pi = self.pi if self.pi is not None else torch.zeros(len(self.d.n_ptr) - 1, 4, 3, device=dev)
        PX = (P + self._lq_n) * 2                             # + the latch D -> Q arcs' pseudo rows (_latch_prepare)
        amax = torch.full((PX, NT), -INF, device=dev); amin = torch.full((PX, NT), INF, device=dev)
        smax = torch.zeros(PX, device=dev); smin = torch.full((PX,), INF, device=dev)
        self._wb = (torch.full((PX,), -INF, device=dev), torch.full((PX,), INF, device=dev))   # wire delay per load row
        amax.view(-1).scatter_reduce_(0, self.in_ix_max, self.in_v_max, 'amax')
        amin.view(-1).scatter_reduce_(0, self.in_ix_min, self.in_v_min, 'amin')
        for rf in (0, 1):
            smax.scatter_reduce_(0, self.in_sl_p * 2 + rf, self.in_sl_v, 'amax')
            smin.scatter_reduce_(0, self.in_sl_p * 2 + rf, self.in_sl_n, 'amin')
        from . import dmp
        # nets driven by input ports: no driver model, the wire alone (dspfWireDelaySlew + thresholdAdjust)
        self._pa_w = []                                       # their wire delays [(rf, max, min)] (attar.eval.timing.crpr)
        if len(self.pa):
            f, t_, w4 = self.n_fr[self.pa], self.n_to[self.pa], elm[self.pa]
            for rf in (0, 1):
                lt = self.sink_thr[t_, rf]
                wds = []
                for A, S, red, w in ((amax, smax, 'amax', w4[:, rf]), (amin, smin, 'amin', w4[:, 2 + rf])):
                    wd, ls = dmp.input_port_load(S[f * 2 + rf], w, lt[:, 0], lt[:, 1], lt[:, 2], lt[:, 3])
                    A.index_reduce_(0, t_ * 2 + rf, A[f * 2 + rf] + wd[:, None], red)
                    S.scatter_reduce_(0, t_ * 2 + rf, ls, red)
                    wds.append(wd)
                self._pa_w.append((rf, *wds))

        rec = []                       # per stage, the gate and wire delays, max and min (required(), attar.eval.timing.crpr)

        def stage(lib, fi, t_, orf, t0, tag, ea, en, sx, sn, arr=None, nol=None, ld=None):
            """Arcs into drivers t_ (output transition orf): gate delays and driver slews (DMP), arrivals at the
            drivers and, through each arc's wire delays (DMP load waveform), at their loads. fi: the arcs' input
            (pin * 2 + transition), or None for launch arcs (arrival t0 into tag). arr: the arcs of the arrival search
            (the others set slews only); slews come from every arc (OpenSTA's delay calculation)."""
            ti = t_ * 2 + orf
            pv = pi[self.pin_net[t_]]                                     # (n, 4, 3)
            n = len(lib)
            rows_ = torch.arange(n, device=dev)
            px, pn = pv[rows_, orf], pv[rows_, 2 + orf]                   # this transition's max / min pi models
            lib2 = torch.cat([lib, lib + self.lmin])                     # the min analysis: the Early library's arcs
            thr = self.t_thr[lib2, torch.cat([orf, orf])]
            # max and min analysis in one batch; the total load is the pi model's (OpenSTA: c1 + c2)
            c2_ = lambda v: torch.cat([v, v])  # noqa: E731
            args = (lib2, c2_(orf), torch.cat([sx, sn]), torch.cat([px[:, 0] + px[:, 2], pn[:, 0] + pn[:, 2]]),
                    torch.cat([px[:, 2], pn[:, 2]]), torch.cat([px[:, 1], pn[:, 1]]), thr)
            if self.host is not None:
                dd, ds, stt = self.host.gate(self.host_tables, *args)
            else:
                dd, ds, stt = arc_eval(self.t_ix1, self.t_ix2, self.t_val, self.t_n, *args, self.steps)
            dmax, dmin, dsmax, dsmin, stx, stn = dd[:n], dd[n:], ds[:n], ds[n:], stt[:n], stt[n:]
            if fi is None:                                     # launch: one tag, the clock edge's arrival t0
                ax = torch.full((len(lib), NT), -INF, device=dev).scatter_(1, tag[:, None], (t0 + dmax)[:, None])
                an = torch.full((len(lib), NT), INF, device=dev).scatter_(1, tag[:, None], (t0 + dmin)[:, None])
            else:
                ax, an = amax[fi] + dmax[:, None], amin[fi] + dmin[:, None]
                if arr is not None:
                    ax = torch.where(arr[:, None], ax, torch.full_like(ax, -INF))
                    an = torch.where(arr[:, None], an, torch.full_like(an, INF))
            amax.index_reduce_(0, ti, ax, 'amax'); amin.index_reduce_(0, ti, an, 'amin')
            smax.scatter_reduce_(0, ti, dsmax, 'amax')
            smin.scatter_reduce_(0, ti, dsmin, 'amin')
            if len(ea):
                sk = self.n_to[en]
                rise = orf[ea] == 0
                lt = self.sink_thr[sk, orf[ea]]
                m = len(ea)
                oe = orf[ea]
                largs = (torch.cat([stx[ea], stn[ea]]), torch.cat([elm[en, oe], elm[en, 2 + oe]]), rise.repeat(2), lt.repeat(2, 1))
                if self.host is not None:
                    w_, l_ = self.host.load(*largs)
                else:
                    w_, l_ = load_eval(*largs, self.steps)
                wx, wn, lsx, lsn = w_[:m], w_[m:], l_[:m], l_[m:]
                si = sk * 2 + orf[ea]
                if nol is not None:                          # latch D -> Q arcs: no load slews (nor wire delays)
                    lsx = torch.where(nol[ea], torch.zeros_like(lsx), lsx)
                    lsn = torch.where(nol[ea], torch.full_like(lsn, INF), lsn)
                smax.scatter_reduce_(0, si, lsx, 'amax')
                smin.scatter_reduce_(0, si, lsn, 'amin')
                self._load_arr(amax, amin, ld, wx, wn)
            z0 = torch.zeros(0, device=dev)
            rec.append((dmax.float(), wx.float() if len(ea) else z0, dmin.float(), wn.float() if len(ea) else z0))
        if self.triton is not None:                              # one fused kernel per level
            pic, elc = pi.contiguous(), elm.contiguous()
            self._rec = []
            for lv, k in zip(self.tri_lev, self._tri_k):
                if k is not None:
                    self._apply_lat(amax, amin, k)
                    self._apply_latch(amax, amin, smax, smin, k)
                self._rec.append(self.triton.stage(self.tri_tables, lv, self.tri_sthr, pic, elc, self.tri_nto, amax,
                                                   amin, smax, smin, self.precision, lmin=self.lmin))
                self._load_arr(amax, amin, self._ld_lc if k is None else self._ld_lev[k], self._rec[-1][1],
                               self._rec[-1][3])
            self._apply_lat(amax, amin, 'end')
            amax, amin, smax, smin = amax[:P * 2], amin[:P * 2], smax[:P * 2], smin[:P * 2]
            smin = torch.where(torch.isfinite(smin), smin, smax)
            self.amax, self.amin = amax.view(P, 2, NT), amin.view(P, 2, NT)
            self.smax, self.smin = smax.view(P, 2), smin.view(P, 2)
            return self._checks()
        if self.lc is not None:
            lib, to, orf, tag, t0, cks = self.lc               # ideal clock: its transition at the register clock pin
            stage(lib, None, to, orf, t0, tag, *self.lc_ex, cks, cks, ld=self._ld_lc)
        for k in range(self.max_level + 1):
            cb = self.cb_lev[k]
            if cb is not None:
                self._apply_lat(amax, amin, k)
                self._apply_latch(amax, amin, smax, smin, k)
                lib, f, t_, orf, irf, ea, en, _ = cb
                fi, arr, nol = self._cb_fwd[k]
                sx = smax[fi]; sn = smin[fi]; sn = torch.where(torch.isfinite(sn), sn, sx)
                stage(lib, fi, t_, orf, None, None, ea, en, sx, sn, arr, nol, self._ld_lev[k])
        self._apply_lat(amax, amin, 'end')
        self._rec = rec
        amax, amin, smax, smin = amax[:P * 2], amin[:P * 2], smax[:P * 2], smin[:P * 2]
        smin = torch.where(torch.isfinite(smin), smin, smax)
        self.amax, self.amin = amax.view(P, 2, NT), amin.view(P, 2, NT)
        self.smax, self.smin = smax.view(P, 2), smin.view(P, 2)
        return self._checks()

    # -- checks -------------------------------------------------------------------------------------------------------------
    def _checks(self, crpr=None):
        """Setup and hold slack per pin (P,), inf where unchecked. crpr: an attar.eval.timing.crpr.Crpr of this run (register
        checks of propagated clocks less the clock reconvergence pessimism, per launch clock pin)."""
        dev, P = self.dev, self.P
        amax, amin, smin = self.amax, self.amin, self.smin
        lt = self.launch_t
        fin = lambda x: torch.where(torch.isnan(x) | ~torch.isfinite(x), torch.full_like(x, INF), x)
        sp = torch.full((P,), INF, device=dev); hp = torch.full((P,), INF, device=dev)
        A = amax.reshape(P * 2, -1)
        for rows, req, rf in self._setup_required():             # setup: required time less arrival, per launch tag
            v = fin(req - A[rows])
            if crpr is not None and rf is not None:
                v = crpr.setup(rf, req, v)
            sp.scatter_reduce_(0, rows // 2, v.amin(1), 'amin')
        if len(self.k_lib):
            lat = self._cap_lat(early=False)                    # hold: the capture clock's late arrival
            cslew = self._cap_slew(self.smax)                   # (OCV: the check reads the opposite analysis's)
            for rf in (0, 1):
                ok = self.t_n[self.k_lib, rf, 0] > 0
                cmin = self._lookup(self.k_lib + self.lmin, rf, smin[self.k_to, rf], cslew)   # hold: the min library
                req_h = (lt[None] + self.rel_hold[:, self.k_ctag].T + lat + cmin[:, None] + self.unc_h[self.k_ck][:, None]
                         - self.k_ctp_max[:, None])
                h = fin(amin[self.k_to, rf] - req_h)
                if crpr is not None:
                    h = crpr.hold(rf, req_h, h)
                h = h.amin(1)
                hp.scatter_reduce_(0, self.k_to, torch.where(ok & ~self.k_setup, h, torch.full_like(h, INF)), 'amin')
        p, rf, ct, off = self.op_ho
        if len(p):
            h = fin(amin[p, rf] - (lt[None] + self.rel_hold[:, ct].T + off[:, None])).amin(1)
            hp.scatter_reduce_(0, p, h, 'amin')
        return sp, hp

    def _cap_lat(self, early):
        """Per register check (n, 1): the capture clock's latency, its ideal latency, or for a propagated clock its
        arrival at the register's clock pin (early for setup, late for hold) less the clock edge."""
        lat = self.lat[self.k_ck] if len(self.clocks) else torch.zeros(len(self.k_lib), device=self.dev)
        if bool(self.prop_clk.any()):
            A = self.amin if early else self.amax                         # (P, 2, NT)
            v = A[self.k_fr, self.k_crf, self.k_ctag] - self.launch_t[self.k_ctag]
            lat = torch.where(self.k_prop & torch.isfinite(v), v, lat)
        pl = getattr(self, '_ideal_pin_lat', None)                 # an ideal clock's pin latency (_pin_latency_setup)
        if pl is not None and len(self.k_lib):
            v = pl[self.k_fr]
            lat = torch.where(torch.isfinite(v) & ~self.k_prop, v, lat)
        return lat[:, None]

    def _cap_slew(self, slew):
        """Per register check: the clock pin's slew in the check's table lookup, the ideal clock's transition or the
        propagated clock's slew at the pin. slew: the opposite analysis's (OpenSTA's default OCV analysis,
        Scene::checkClkSlewMinMax): min for setup, max for hold."""
        if not bool(self.prop_clk.any()):
            return self.k_cslew
        return torch.where(self.k_prop, slew[self.k_fr, self.k_crf], self.k_cslew)

    def _setup_required(self):
        """Setup required times at the endpoints of the last run, per launch tag: [(rows pin * 2 + transition,
        required (n, NT), the transition of register checks (rows k_to * 2 + rf) or None)], inf where a check does not apply. Register checks (setup time from the data and clock
        slews), output delays, and path delay exceptions (their own tag). An endpoint's setup slack is its required
        time less its arrival (_checks); every other pin's goes back from here (required)."""
        dev, smax, lt, NT = self.dev, self.smax, self.launch_t, self.NT
        out = []
        if len(self.k_lib):
            lat = self._cap_lat(early=True)                     # setup: the capture clock's early arrival
            cslew = self._cap_slew(self.smin)                   # (OCV: the check reads the opposite analysis's)
            for rf in (0, 1):
                ok = self.t_n[self.k_lib, rf, 0] > 0
                cmax = self._lookup(self.k_lib, rf, smax[self.k_to, rf], cslew)
                req = (lt[None] + self.rel_setup[:, self.k_ctag].T + lat - cmax[:, None] - self.unc_s[self.k_ck][:, None]
                       - self.k_ctp_min[:, None])
                if self._lq_chk is not None:
                    req = self._latch_required(req, rf)
                out.append((self.k_to * 2 + rf, torch.where((ok & self.k_setup)[:, None], req, torch.full_like(req, INF)),
                            rf))
        p, rf, ct, off = self.op_su
        if len(p):
            out.append((p * 2 + rf, lt[None] + self.rel_setup[:, ct].T + off[:, None], None))

        def one_tag(rows, tag, v):                                  # a required time for one tag only
            req = torch.full((len(rows), NT), INF, device=dev)
            return rows, req.scatter_(1, tag[:, None], v[:, None]), None
        # path delay exceptions: registers (setup time from the constrained slew) and output ports
        if len(self.k_lib) and len(self.kx[0]):
            a_, tg, rq = self.kx
            to = self.k_to[a_]
            cs_ = self._cap_slew(self.smin)[a_]                       # the propagated clock's slew, as checks
            if bool(self.prop_clk.any()):                              # a propagated clock's latency: its arrival
                rq = torch.where(self.k_prop[a_] & ~self.kx_ignore_lat,
                                 rq - self.lat[self.k_ck[a_]] + self._cap_lat(early=True)[a_, 0], rq)
            for rf in (0, 1):
                ok = self.t_n[self.k_lib[a_], rf, 0] > 0
                cst = self._lookup(self.k_lib[a_], rf, smax[to, rf], cs_)
                v = rq - cst - self.k_ctp_min[a_]
                out.append(one_tag(to * 2 + rf, tg, torch.where(ok, v, torch.full_like(v, INF))))
        p, rf, tg, rq = self.op_ex
        if len(p):
            out.append(one_tag(p * 2 + rf, tg, rq))
        return out

    # -- required times: pin and net slack (setup) ------------------------------------------------------------------------
    def required(self):
        """Setup required times of the last run (OpenSTA's, max analysis): (r, through) with r (P * 2, NT) at every
        net sink, cell input and input port (pin * 2 + transition, per launch tag), and through (P * 2,) at every
        driver pin the worst slack of the paths through it (a load's wire delay is the largest over its driver's arcs,
        as in the forward pass). Lazy: d.timing() only keeps the gate and wire delays it computed
        (one float per arc and per load); this goes back through the levels with index reductions only."""
        dev, P, NT = self.dev, self.P, self.NT
        A = self.amax.reshape(P * 2, NT); S = self.smax.reshape(-1)
        r = torch.full((P * 2, NT), INF, device=dev)
        for rows, req, _ in self._setup_required():
            r.index_reduce_(0, rows, torch.where(torch.isnan(req), INF, req), 'amin')   # NaN: no relationship
        through = torch.full((P * 2,), INF, device=dev)
        levs = []                                   # as the forward pass ran them: launch arcs, then level by level
        if self.lc is not None:
            lib, to, orf, tag, t0, cks = self.lc
            levs.append((lib, None, to, orf, cks, (tag, t0), *self.lc_ex, None))
        for cb in self.cb_lev:
            if cb is not None:
                lib, f, t_, orf, irf, ea, en, arr = cb
                fi = f * 2 + irf
                levs.append((lib, fi, t_, orf, None, None, ea, en, arr))
        if levs:
            assert len(self._rec) == len(levs), 'the delays of the last run do not match its levels'
            cat = lambda k: torch.cat([L[k] for L in levs])  # noqa: E731
            t_, orf, en = cat(2), cat(3), cat(7)
            off = np.cumsum([0] + [len(L[0]) for L in levs])
            ea = torch.cat([L[6] + int(o) for L, o in zip(levs, off)])
            dmax = torch.cat([x[0] for x in self._rec])
            si = self.n_to[en] * 2 + orf[ea]
            wx = self._wb[0][si]                                    # the loads' wire delays (_load_arr)
            loff = np.searchsorted(ea.cpu().numpy(), off)          # the loads of each level (ea ascends)
            for i in range(len(levs) - 1, -1, -1):
                a0, a1, l0, l1 = int(off[i]), int(off[i + 1]), int(loff[i]), int(loff[i + 1])
                fi, launch = levs[i][1], levs[i][5]
                d_ = dmax[a0:a1, None]
                ra = torch.full((a1 - a0, NT), INF, device=dev)     # required at the driver, through each arc
                ra.index_reduce_(0, ea[l0:l1] - a0, r[si[l0:l1]] - wx[l0:l1, None], 'amin')
                if levs[i][8] is not None:                         # slew-only arcs carry no path
                    ra = torch.where(levs[i][8][:, None], ra, torch.full_like(ra, INF))
                if launch is None:
                    ax = A[fi] + d_
                else:                                              # launch: one tag, the clock edge's arrival
                    tag, t0 = launch
                    ax = torch.full_like(ra, -INF).scatter_(1, tag[:, None], (t0 + dmax[a0:a1])[:, None])
                through.scatter_reduce_(0, t_[a0:a1] * 2 + orf[a0:a1], (ra - ax).amin(1), 'amin')
                if fi is not None:
                    r.index_reduce_(0, fi, ra - d_, 'amin')
        if len(self.pa):                                           # nets driven by input ports: the wire alone
            from . import dmp
            f, t_, w4 = self.n_fr[self.pa], self.n_to[self.pa], self._elm[self.pa]
            for rf in (0, 1):
                lt = self.sink_thr[t_, rf]
                wd, _ = dmp.input_port_load(S[f * 2 + rf], w4[:, rf], lt[:, 0], lt[:, 1], lt[:, 2], lt[:, 3])
                r.index_reduce_(0, f * 2 + rf, r[t_ * 2 + rf] - wd[:, None], 'amin')
        return r, through

    def path_prev(self):
        """The arrival predecessor of every pin transition and tag of the last run: prev (P * 2, NT), the row (pin * 2
        + transition) whose arrival in the tag plus the step's delay makes this row's arrival in that tag, -1 at a
        startpoint. At a net sink: its driver, same transition (the wire); at a cell output: among the search arcs
        into it, the input transition with the largest arrival + the arc's delay of the last run (its recorded gate
        delay: nothing is recomputed), as the forward pass took the maximum; ties go to the rise input, then the lower
        arc index. Also wire (P * 2,) bool: the step into the row is a wire. Index reductions over the levels."""
        dev, P, NT = self.dev, self.P, self.NT
        A = self.amax.reshape(P * 2, NT)
        i32 = torch.int32                                            # (rows and keys fit: half the memory)
        prev = torch.full((P * 2, NT), -1, device=dev, dtype=i32)
        wire = torch.zeros(P * 2, device=dev, dtype=torch.bool)
        for rf in (0, 1):                                            # net sinks: their driver, through the wire
            s_, f_ = self.n_to * 2 + rf, self.n_fr * 2 + rf
            ok = torch.isfinite(A[s_]) & torch.isfinite(A[f_])
            prev[s_] = torch.where(ok, f_[:, None].to(i32), prev[s_])
            wire[s_] = True
        cbs = [(cb, src) for cb, src in zip(self.cb_lev, self._cb_src) if cb is not None]
        if cbs:
            assert len(self._rec) == len(cbs) + (self.lc is not None), \
                'the delays of the last run do not match its levels'
            recs = self._rec[1:] if self.lc is not None else self._rec
            big = 2 ** 31 - 1
            best = torch.full((P * 2 * NT,), -INF, device=dev, dtype=A.dtype)
            kmin = torch.full((P * 2 * NT,), big, device=dev, dtype=i32)
            tg = torch.arange(NT, device=dev)
            span = max(int(len(self.c_lib)), 1)
            for (cb, src), rec in zip(cbs, recs):                    # a level at a time: its arcs' outputs
                _, f, t_, orf, irf, _, _, arr = cb
                arc = torch.as_tensor(src, device=dev)
                fi, ti = f * 2 + irf, t_ * 2 + orf
                v = A[fi] + rec[0].to(A.dtype)[:, None]
                v = torch.where(arr[:, None] & torch.isfinite(A[fi]), v, torch.full_like(v, -INF))
                ix = (ti[:, None] * NT + tg).flatten()
                v = v.flatten()
                best.scatter_reduce_(0, ix, v, 'amax')
                win = (v == best[ix]) & torch.isfinite(v)
                key = torch.where(win, (irf * span + arc)[:, None].expand(-1, NT).flatten().to(i32),
                                  torch.full(ix.shape, big, device=dev, dtype=i32))
                kmin.scatter_reduce_(0, ix, key, 'amin')
                sel = win & (key == kmin[ix])
                prev.view(-1)[ix[sel]] = fi[:, None].expand(-1, NT).flatten()[sel].to(i32)
                wire[ti] = False
        return prev, wire

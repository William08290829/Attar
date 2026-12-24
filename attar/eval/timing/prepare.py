"""What the timer prepares once per design (attar.eval.timing.sta.Timer): the static arrays of the arrival search,
pin clock latencies, latches, the loads' indices and the fused GPU kernels' per-level arrays."""
import numpy as np
import torch

from ... import _d2h
from .ir import S_NEG, S_NON, S_POS, T_COMB, T_FALL_EDGE, T_HOLD_F, T_RISE_EDGE, T_SETUP_F, T_SETUP_R, T_TRISTATE
from .clocks import _latch_relationships
from .tables import INF


class PrepareMixin:
    """The timer's static preparation (attar.eval.timing.sta.Timer)."""

    # -- static preparation (independent of the placement) -----------------------------------------------------------
    def _prepare_static(self):
        dev, P = self.dev, self.P
        C = len(self.clocks)
        # set_max_delay -from / -to: one extra tag each (paths from its startpoints, checked at its endpoints only)
        pds = self.info.get('path_delays', [])
        self.ex = [e for e in pds if e['kind'] == 'max' and e['from'] and e['to']]
        for e in pds:
            if not (e['kind'] == 'max' and e['from'] and e['to']):
                self._limit('set_%s_delay %s not applied (only set_max_delay with both -from and -to is modeled)'
                            % (e['kind'], ' '.join(o for o in ('-from', '-to') if e.get(o[1:])) or 'without -from / -to'))
        X = len(self.ex)
        self.NT = NT = max(1, 2 * C + X)
        cell_of = self.p_cell_np
        ex_from = [set(e['from']) for e in self.ex]; ex_to = [set(e['to']) for e in self.ex]
        T = lambda x, dt=torch.long: torch.as_tensor(np.asarray(x), device=dev, dtype=dt)
        # input ports: arrival entries (flat index into (P, 2, NT)) and slews
        ix_max, v_max, ix_min, v_min, sl_p, sl_v, sl_n = [], [], [], [], [], [], []
        wf = self.wf.cpu().numpy(); lat = self.lat.cpu().numpy()
        prop = self.prop_clk
        for p, ci, e in self.in_delay:
            edge = 1 if e['clock_fall'] else 0
            base = float(wf[ci, edge]) + (0.0 if e['network_latency_included'] or prop[ci] else float(lat[ci]))
            rfs = [0, 1] if not (e['rise'] or e['fall']) else ([0] if e['rise'] else [1])
            for rf in rfs:
                k = (p * 2 + rf) * NT + 2 * ci + edge
                if not e['min']:
                    ix_max.append(k); v_max.append(base + e['value'])
                if not e['max']:
                    ix_min.append(k); v_min.append(base + e['value'])
            sl_p.append(p); sl_v.append(self.in_slew.get(p, 0.0)); sl_n.append(self.in_slew_min.get(p, 0.0))
        # propagated clocks: the source's rise at the rising edge, its fall at the falling edge (+ source latency),
        # its slew the port's (set_input_transition)
        for ci, c in enumerate(self.clocks):
            if not prop[ci]:
                continue
            for p in np.nonzero(np.isin(self.p_cell_np, c['sources']) & (self.d.raw['p_mpin'] < 0))[0].tolist():
                for rf in (0, 1):
                    k = (p * 2 + rf) * NT + 2 * ci + rf
                    v = float(wf[ci, rf]) + float(c.get('source_latency', 0.0))
                    ix_max.append(k); v_max.append(v); ix_min.append(k); v_min.append(v)
                sl_p.append(p); sl_v.append(self.in_slew.get(p, 0.0)); sl_n.append(self.in_slew_min.get(p, 0.0))
        seen = set(sl_p)
        for p in list(self.in_slew) + [q for q in self.in_slew_min if q not in self.in_slew]:
            if p not in seen and not self.clk_of[p] >= 0:   # set_input_transition sets a port's slew, input delay or not
                seen.add(p); sl_p.append(p); sl_v.append(self.in_slew.get(p, 0.0)); sl_n.append(self.in_slew_min.get(p, 0.0))
        self.in_ix_max, self.in_v_max = T(ix_max), T(v_max, torch.float32)
        self.in_ix_min, self.in_v_min = T(ix_min), T(v_min, torch.float32)
        self.in_sl_p, self.in_sl_v, self.in_sl_n = T(sl_p), T(sl_v, torch.float32), T(sl_n, torch.float32)
        if NT > 2 * C:                                  # exception tags: no clock relationship (NaN: not checked)
            pad = lambda m: torch.nn.functional.pad(m, (0, NT - m.shape[1], 0, NT - m.shape[0]), value=float('nan'))
            self.rel_setup, self.rel_hold = pad(self.rel_setup), pad(self.rel_hold)
        # exception startpoints: input ports (arrival = their input delay, else 0)
        in_d = {}
        for p, _ci, e in self.in_delay:
            if not e['min']:
                in_d[p] = max(in_d.get(p, -INF), e['value'])
        ex_ix, ex_v = [], []
        tp = np.nonzero(self.d.raw['p_mpin'] < 0)[0]
        port_pins = dict(zip(cell_of[tp].tolist(), tp.tolist()))
        self.ex_ports = set()                                      # where data starts too (_reachable)
        for i in range(len(self.ex)):
            for c in ex_from[i]:
                p = port_pins.get(c)
                if p is not None and self.clk_of[p] < 0:
                    self.ex_ports.add(p)
                    for rf in (0, 1):
                        ex_ix.append((p * 2 + rf) * NT + 2 * C + i); ex_v.append(in_d.get(p, 0.0))
        self.in_ix_max = torch.cat([self.in_ix_max, T(ex_ix)]); self.in_v_max = torch.cat([self.in_v_max, T(ex_v, torch.float32)])
        tn = _d2h.numpy(self.t_n)
        # launch arcs: (arc, output transition) where the table exists; their tag and clock arrival
        clk_of, par = torch.as_tensor(self.clk_of, device=dev), torch.as_tensor(self.par, device=dev)
        if len(self.l_lib):
            ll = self.l_lib.cpu().numpy()
            a_i, o_i = [], []
            for orf in (0, 1):
                m = np.nonzero(tn[ll, orf, 0] > 0)[0]
                a_i.append(m); o_i.append(np.full(len(m), orf))
            a_i, o_i = T(np.concatenate(a_i)), T(np.concatenate(o_i))
            ck = clk_of[self.l_fr[a_i]]
            edge = (self.l_type[a_i] == T_FALL_EDGE).long() ^ par[self.l_fr[a_i]]
            cks = self.ctr[ck, (self.l_type[a_i] == T_FALL_EDGE).long()]     # the clock pin's slew
            lc = [(self.l_lib[a_i], self.l_to[a_i], o_i, 2 * ck + edge, self.wf[ck, edge] + self.lat[ck], cks)]
            lsrc = [_d2h.numpy(a_i)]
            llat = [np.ones(len(a_i), bool)]                    # t0 includes the clock's latency
            lcell = cell_of[_d2h.numpy(self.l_fr[a_i])]
            for i, e in enumerate(self.ex):
                m = T(np.nonzero(np.isin(lcell, list(ex_from[i])))[0])
                if len(m):
                    t0 = self.wf[ck[m], edge[m]] + (0.0 if e['ignore_clock_latency'] else self.lat[ck[m]])
                    lc.append((self.l_lib[a_i][m], self.l_to[a_i][m], o_i[m], torch.full_like(m, 2 * C + i), t0, cks[m]))
                    lsrc.append(lsrc[0][m.cpu().numpy()])
                    llat.append(np.full(len(m), not e['ignore_clock_latency']))
            self.lc = tuple(torch.cat([x[j] for x in lc]) for j in range(6))
            self._lc_src = np.concatenate(lsrc)                 # l-selection index of each launch entry
            self._lc_lat = np.concatenate(llat)
        else:
            self.lc = None
        # data net arcs grouped by driver: a driver's arcs expand to its loads (OpenSTA: gate delay + wire delay per arc)
        # (on the device: these are the timer's largest arrays)
        nf = self.n_fr
        na_o = torch.sort(nf, stable=True)[1]
        na_ptr = torch.searchsorted(nf[na_o], torch.arange(P + 1, device=dev))

        def expand(drv):
            """For arcs into driver pins drv: (arc index, net arc index) for every load of the driver."""
            lo = na_ptr[drv]
            rep_ = na_ptr[drv + 1] - lo
            tot = int(rep_.sum())
            ai = torch.repeat_interleave(torch.arange(len(drv), device=dev), rep_, output_size=tot)
            ni = na_o[torch.repeat_interleave(lo - torch.cumsum(rep_, 0) + rep_, rep_, output_size=tot)
                      + torch.arange(tot, device=dev)]
            return ai, ni
        # nets driven by input ports (no gate: DelayCalcBase::dspfWireDelaySlew)
        pm_t = torch.as_tensor(self.d.raw['p_mpin'], device=dev)
        self.pa = torch.nonzero(pm_t[nf] < 0).flatten()
        # cell arcs per level: (arc, output transition, input transition) allowed by the sense, with a table
        cl, cs, clev, csl, carr, ctype = self.c_lib, self.c_sense, self.c_lev, self.c_sense_lib, self.c_arr, self.c_type
        comb = (ctype == T_COMB) | (ctype == T_TRISTATE)
        allowed = lambda sense, irf, orf: ((sense == S_NON) | ((sense == S_POS) & (irf == orf))  # noqa: E731
                                           | ((sense == S_NEG) & (irf != orf)))
        combos = []
        for orf in (0, 1):
            for irf in (0, 1):
                # delay calculation: the Liberty sense (an edge arc: from its clock edge); the search: the sim's
                ok = (self.t_n[cl, orf, 0] > 0) & (~comb | allowed(csl, irf, orf))
                ok &= torch.where(ctype == T_RISE_EDGE, irf == 0, torch.where(ctype == T_FALL_EDGE, irf == 1, True))
                m = torch.nonzero(ok).flatten()
                arr = carr[m] & (~comb[m] | allowed(cs[m], irf, orf))
                combos.append(torch.stack([m, torch.full_like(m, orf), torch.full_like(m, irf), arr.long()], 1))
        cb = torch.cat(combos)
        cb = cb[torch.sort(clev[cb[:, 0]], stable=True)[1]]
        n_lv = torch.bincount(clev[cb[:, 0]], minlength=self.max_level + 1).cpu().numpy() if len(cb) else \
            np.zeros(self.max_level + 1, np.int64)
        ea_all, en_all = expand(self.c_to[cb[:, 0]])                    # lanes ascend by entry
        e_off = np.concatenate([[0], np.cumsum(n_lv)])
        l_off = torch.searchsorted(ea_all, torch.as_tensor(e_off, device=dev)).cpu().numpy()
        src_all = _d2h.numpy(cb[:, 0])
        self.cb_lev = []
        self._cb_src = []                                        # c-selection index of each entry, per level
        for k in range(self.max_level + 1):
            a0, a1, l0, l1 = int(e_off[k]), int(e_off[k + 1]), int(l_off[k]), int(l_off[k + 1])
            self._cb_src.append(src_all[a0:a1] if a1 > a0 else None)
            if a1 > a0:
                x = cb[a0:a1]
                a_ = x[:, 0]
                self.cb_lev.append((self.c_lib[a_], self.c_fr[a_], self.c_to[a_], x[:, 1].contiguous(),
                                    x[:, 2].contiguous(), ea_all[l0:l1] - a0, en_all[l0:l1], x[:, 3].bool()))
            else:
                self.cb_lev.append(None)
        if self.lc is not None:
            self.lc_ex = expand(self.lc[1])
        # register checks
        if len(self.k_lib):
            ck = clk_of[self.k_fr]
            fall_chk = (self.k_type == T_SETUP_F) | (self.k_type == T_HOLD_F)
            self.k_ctag = 2 * ck + (fall_chk.long() ^ par[self.k_fr])
            self.k_setup = (self.k_type == T_SETUP_R) | (self.k_type == T_SETUP_F)
            self.k_ck = ck
            crf = fall_chk.long()                          # the clock pin's transition at the check
            self.k_cslew = self.ctr[ck, crf]               # its slew (ideal clock: set_clock_transition)
            self.k_ctp_min = self.pin_ctp[self.k_fr, 0, crf]; self.k_ctp_max = self.pin_ctp[self.k_fr, 1, crf]
            self.k_crf = crf
            self.k_prop = torch.as_tensor(self.prop_clk, device=dev)[ck] if C else torch.zeros_like(ck, dtype=torch.bool)
            kcell = cell_of[self.k_to.cpu().numpy()]; ks = self.k_setup.cpu().numpy()
            ea, et, er = [], [], []
            lat_k = self.lat[ck].cpu().numpy() if C else np.zeros(len(kcell))
            for i, e in enumerate(self.ex):
                m = np.nonzero(np.isin(kcell, list(ex_to[i])) & ks)[0]
                ea.append(m); et.append(np.full(len(m), 2 * C + i))
                er.append(e['value'] + (np.zeros(len(m)) if e['ignore_clock_latency'] else lat_k[m]))
            self.kx = (T(np.concatenate(ea)) if ea else T([]), T(np.concatenate(et)) if et else T([]),
                       T(np.concatenate(er)) if er else T([], torch.float32))
            self.kx = (self.kx[0], self.kx[1], self.kx[2].float())
            self.kx_ignore_lat = T(np.concatenate([np.full(len(m), bool(e['ignore_clock_latency']))
                                                   for m, e in zip(ea, self.ex)]) if ea else np.zeros(0, bool),
                                   torch.bool)
        # output ports: (pin, transition, capture tag, offset) for setup and for hold
        su, ho = [], []
        unc_s, unc_h = self.unc_s.cpu().numpy(), self.unc_h.cpu().numpy()
        for p, ci, e in self.out_delay:
            edge = 1 if e['clock_fall'] else 0
            l_ = 0.0 if e['network_latency_included'] or prop[ci] else float(lat[ci])
            rfs = [0, 1] if not (e['rise'] or e['fall']) else ([0] if e['rise'] else [1])
            for rf in rfs:
                if not e['min']:
                    su.append((p, rf, 2 * ci + edge, l_ - e['value'] - float(unc_s[ci])))
                if not e['max']:
                    ho.append((p, rf, 2 * ci + edge, l_ - e['value'] + float(unc_h[ci])))
        mk = lambda L: (T([x[0] for x in L]), T([x[1] for x in L]), T([x[2] for x in L]), T([x[3] for x in L], torch.float32))
        out_d = {}
        for p, _ci, e in self.out_delay:
            if not e['min']:
                out_d[p] = max(out_d.get(p, -INF), e['value'])
        ox = []
        for i, e in enumerate(self.ex):
            for c in ex_to[i]:
                p = port_pins.get(c)
                if p is not None:
                    for rf in (0, 1):
                        ox.append((p, rf, 2 * C + i, e['value'] - out_d.get(p, 0.0)))
        self.op_su, self.op_ho = mk(su), mk(ho)
        self.op_ex = mk(ox)
        tags = torch.arange(NT, device=dev)
        self.launch_t = torch.zeros(NT, device=dev)
        if C:
            self.launch_t[:2 * C] = self.wf[tags[:2 * C] // 2, tags[:2 * C] % 2]
        self._pin_latency_setup()
        self._latch_prepare()

    def _pin_latency_setup(self):
        """Pin clock latencies (set_clock_latency on pins, timing.json 'pin_latency'), as OpenSTA's Search::mutateTag: where
        a propagated clock reaches such a pin its arrival becomes the ideal clock edge + source latency + the pin's
        latency (to_latency), and from there the clock is not propagated (no CRPR: Crpr requires propagated clock
        infos); the pin's slew stays the propagated one (ClkNetwork does not make it ideal). Each override is written
        into the arrivals after the pin's own arrival is final (the stage of its level), before any arc out of it.
        _lat_at: stage level (or 'end') -> (flat index, value) for the max and the min arrivals."""
        self._lat_pins = np.zeros(0, np.int64)
        self._lat_at = {}
        self._ideal_pin_lat = None
        pl = self.info.get('pin_latency') or []
        if not pl:
            return
        NT, dev = self.NT, self.dev
        wf = self.wf.cpu().numpy()
        cidx = {k: i for i, k in enumerate(self.clock_names)}
        src_lat = [float(c.get('source_latency', 0.0)) for c in self.clocks]
        slot, skipped = {}, 0
        ideal = np.full(self.P, np.nan)
        for e in pl:
            p = int(e['pin'])
            cis = [cidx[e['clock']]] if e.get('clock') in cidx else ([int(self.clk_of[p])] if self.clk_of[p] >= 0 else [])
            for ci in cis:
                if not self.prop_clk[ci]:
                    # an ideal clock's pin latency (OpenSTA: the ideal clock network delay at the pin is the pin's
                    # latency instead of the clock's, at launch and at capture; e.g. pre-CTS timing of an SDC with
                    # useful-skew pin latencies). Modeled for -rise and -fall, -min and -max alike
                    if sorted(e['rf']) == [0, 1] and sorted(e['mm']) == ['max', 'min']:
                        ideal[p] = float(e['value'])
                    else:
                        skipped += 1
                    continue
                for rf in e['rf']:
                    edge = rf ^ int(self.par[p])
                    v = float(wf[ci, edge]) + src_lat[ci] + float(e['value'])
                    s_ = slot.setdefault((p, rf, 2 * ci + edge), [np.nan, np.nan])
                    for mm in e['mm']:
                        s_[0 if mm == 'max' else 1] = v
        if skipped:
            self._limit('%d pin clock latencies on ideal clocks with -rise / -fall / -min / -max are not modeled'
                        % skipped)
        if np.isfinite(ideal).any():
            self._ideal_pin_lat = torch.as_tensor(ideal, device=dev, dtype=torch.float32)
            if self.lc is not None:                     # launch: the pin's latency replaces the clock's
                lib, to, orf, tag, t0, cks = self.lc
                fr = self.l_fr[torch.as_tensor(self._lc_src, device=dev)]
                v = self._ideal_pin_lat[fr]
                ok = torch.isfinite(v) & torch.as_tensor(self._lc_lat, device=dev)
                ck = torch.as_tensor(self.clk_of, device=dev)[fr].clamp(min=0)
                self.lc = (lib, to, orf, tag, torch.where(ok, t0 - self.lat[ck] + v, t0), cks)
        if not slot:
            return
        keys = np.array(list(slot), np.int64).reshape(-1, 3)
        vals = np.array(list(slot.values()), np.float64).reshape(-1, 2)
        pins = keys[:, 0]
        self._lat_pins = np.unique(pins)
        # a pin with clock pins after it (not a register clock pin): only its own arrival is overridden here
        leaf = np.zeros(self.P, bool)
        leaf[self.k_fr.cpu().numpy()] = True
        if len(self.l_fr):
            leaf[self.l_fr.cpu().numpy()] = True
        lf = self.c_fr[self.c_type == T_RISE_EDGE].cpu().numpy(), self.c_fr[self.c_type == T_FALL_EDGE].cpu().numpy()
        leaf[np.concatenate(lf)] = True
        if (~leaf[self._lat_pins]).any():
            self._limit('%d pin clock latencies on pins that are not register clock pins: the clock after them '
                        'stays propagated' % int((~leaf[self._lat_pins]).sum()))
        stage_lv = np.array([k for k in range(self.max_level + 1) if self.cb_lev[k] is not None], np.int64)
        pos = np.searchsorted(stage_lv, self.level[pins])          # the first stage at or after the pin's level
        at = np.where(pos < len(stage_lv), stage_lv[np.minimum(pos, max(len(stage_lv) - 1, 0))], -1)
        flat = (keys[:, 0] * 2 + keys[:, 1]) * NT + keys[:, 2]
        for a in np.unique(at):
            m = at == a
            mx, mn = m & np.isfinite(vals[:, 0]), m & np.isfinite(vals[:, 1])
            T_ = lambda x, dt=torch.long: torch.as_tensor(x, device=dev, dtype=dt)  # noqa: E731
            self._lat_at['end' if a < 0 else int(a)] = (T_(flat[mx]), T_(vals[mx, 0], torch.float32),
                                                         T_(flat[mn]), T_(vals[mn, 1], torch.float32))

    def _latch_prepare(self):
        """Clocked latch D -> Q arcs, as OpenSTA's Latches::latchOutArrival / latchRequired: the stage of such an arc
        reads its own rows of the arrival buffers (pseudo rows after the pins'), written just before the stage
        (_apply_latch) from D's final arrivals: per launch tag, data arriving after the enable opens (enable arrival:
        the latch setup cycle's opening + the enable clock's early latency) passes, at most max_borrow late (the enable
        pulse width less the open / close latency difference and the latch setup time), moved into the enable clock's
        cycle and carried as data of the enable's opening edge. Max analysis only (the min one passes nothing through
        a latch); no CRPR, no set_max_time_borrow. _cb_fwd: per level the stage's (input rows, arrival mask)."""
        dev, P, C = self.dev, self.P, len(self.clocks)
        self._lq_n, self._lq_at, self._lq_chk = 0, {}, None
        self._lq_sel = self._lq_en = np.zeros(0, np.int64)      # the clocked latch D -> Q arcs (c-selection), enables
        self._cb_fwd = [None if cb is None else (cb[1] * 2 + cb[4], cb[7], torch.zeros_like(cb[7]))
                        for cb in self.cb_lev]
        c = self._lq_c
        if not len(c) or not C:
            self._load_indices()
            return
        cfr, cto = self.c_fr.cpu().numpy(), self.c_to.cpu().numpy()
        _, fr, to, atype, _ = self._arcs_all
        en_of = {}                                               # Q -> (enable pin, its opening transition)
        for i in np.nonzero(np.isin(atype, (T_RISE_EDGE, T_FALL_EDGE)) & np.isin(to, cto[c]))[0]:
            en_of.setdefault(int(to[i]), (int(fr[i]), 0 if atype[i] == T_RISE_EDGE else 1))
        keep = np.array([int(cto[x]) in en_of and self.clk_of[en_of[int(cto[x])][0]] >= 0 for x in c], bool)
        c = c[keep]
        if not len(c):
            self._load_indices()
            return
        jof = {int(x): j for j, x in enumerate(c)}
        self._lq_n = len(c)
        D, Q = cfr[c], cto[c]
        E = np.array([en_of[int(q)][0] for q in Q]); orf_e = np.array([en_of[int(q)][1] for q in Q])
        self._lq_sel, self._lq_en = c.astype(np.int64), E.astype(np.int64)
        ci = self.clk_of[E]; rf_e = orf_e ^ self.par[E]
        tag_e, tag_c = 2 * ci + rf_e, 2 * ci + (1 - rf_e)
        wf = self.wf.cpu().numpy(); per = np.array([cc['period'] for cc in self.clocks])
        hi = wf[ci, 1] - wf[ci, 0]
        pulse = np.where(rf_e == 0, hi, per[ci] - hi)
        # the latch setup check (enable closing edge -> D)
        kidx = np.full(len(c), -1, np.int64)
        if len(self.k_lib):
            kk = {}
            kf, kt, ky = self.k_fr.cpu().numpy(), self.k_to.cpu().numpy(), self.k_type.cpu().numpy()
            for i in range(len(kf)):
                kk.setdefault((int(kf[i]), int(kt[i]), int(ky[i])), i)
            for j in range(len(c)):
                kidx[j] = kk.get((int(E[j]), int(D[j]), T_SETUP_R if orf_e[j] == 1 else T_SETUP_F), -1)
        req, sh = _latch_relationships(self.clocks)
        T_ = lambda x, dt=torch.long: torch.as_tensor(np.asarray(x), device=dev, dtype=dt)  # noqa: E731
        f32 = torch.float32
        # the latch D setup checks (Latches::latchRequired): required = the enable's opening if data arrives before it,
        # the arrival while borrowing, the register check's (closing edge) beyond max_borrow
        _, first = np.unique(kidx, return_index=True)
        first = first[kidx[first] >= 0]
        if len(first):
            self._lq_chk = dict(k=T_(kidx[first]), E=T_(E[first]), oe=T_(orf_e[first]), tag_e=T_(tag_e[first]),
                                ci=T_(ci[first]), prop=T_(self.prop_clk[ci[first]], torch.bool),
                                req=T_(req[:, tag_e[first]].T, f32))
        cs = self.c_sense.cpu().numpy()
        for k, cb in enumerate(self.cb_lev):
            if cb is None:
                continue
            src = self._cb_src[k]
            m = np.isin(src, c)
            if not m.any():
                continue
            irf, orf = cb[4].cpu().numpy(), cb[3].cpu().numpy()
            js = np.array([jof.get(int(x), 0) for x in src])
            fi = np.where(m, (P + js) * 2 + irf, cb[1].cpu().numpy() * 2 + irf)
            sense = cs[src]
            ok = (sense == S_NON) | ((sense == S_POS) & (irf == orf)) | ((sense == S_NEG) & (irf != orf))
            arr = np.where(m, ok, cb[7].cpu().numpy())
            self._cb_fwd[k] = (T_(fi), T_(arr, torch.bool), T_(m, torch.bool))
            jj = np.unique(js[m])                                 # the latch arcs whose rows this stage reads
            self._lq_at[k] = dict(
                rows=T_(P + jj), D=T_(D[jj]), E=T_(E[jj]), oe=T_(orf_e[jj]), ce=T_(1 - orf_e[jj]),
                tag_e=T_(tag_e[jj]), tag_c=T_(tag_c[jj]), ci=T_(ci[jj]),
                prop=T_(self.prop_clk[ci[jj]], torch.bool), pulse=T_(pulse[jj], f32),
                kidx=T_(np.maximum(kidx[jj], 0)), has_k=T_(kidx[jj] >= 0, torch.bool),
                req=T_(req[:, tag_e[jj]].T, f32), sh=T_(sh[:, tag_e[jj]].T, f32))
        self._load_indices()

    def _load_indices(self):
        """Per stage, how its loads' arrivals are made (_load_arr): OpenSTA's graph delay calculation keeps one wire
        delay per wire edge and transition, the largest over the driver's arcs (GraphDelayCalc::annotateLoadDelaySlew
        merges), but none from a latch D -> Q arc (annotateDelaysSlews); a load's arrival is its driver's + that delay.
        Per stage (lane -> its (load, transition), those rows, their drivers' rows, the lanes that count)."""
        def index(t_, orf, ea, en, nol):
            si = self.n_to[en] * 2 + orf[ea]
            u, inv = torch.unique(si, return_inverse=True)
            d = torch.zeros(len(u), dtype=torch.long, device=self.dev).scatter_(0, inv, t_[ea] * 2 + orf[ea])
            return inv, u, d, ~nol[ea]
        self._ld_lev = [None if cb is None else index(cb[2], cb[3], cb[5], cb[6], fw[2])
                        for cb, fw in zip(self.cb_lev, self._cb_fwd)]
        self._ld_lc = None
        if self.lc is not None:
            lib, to, orf, tag, t0, cks = self.lc
            self._ld_lc = index(to, orf, *self.lc_ex, torch.zeros_like(lib, dtype=torch.bool))

    def _load_arr(self, amax, amin, ld, wx, wn):
        """One stage's load arrivals (see _load_indices), the wire delays kept across stages in self._wb."""
        inv, u, d, ok = ld
        if not len(u):
            return
        wbx, wbn = self._wb
        wbx.scatter_reduce_(0, u[inv], torch.where(ok, wx, torch.full_like(wx, -INF)), 'amax')
        wbn.scatter_reduce_(0, u[inv], torch.where(ok, wn, torch.full_like(wn, INF)), 'amin')
        amax.index_reduce_(0, u, amax[d] + wbx[u][:, None], 'amax')
        amin.index_reduce_(0, u, amin[d] + wbn[u][:, None], 'amin')

    def _latch_required(self, req, rf):
        """Register check required times (n_k, NT) with the latch D checks' (see _latch_prepare): min(the closing
        edge's, max(the enable's opening, the arrival)), per data tag."""
        g = self._lq_chk
        C2 = 2 * len(self.clocks)
        E, k = g['E'], g['k']
        lt = self.launch_t
        open_lat = torch.where(g['prop'], self.amin[E, g['oe'], g['tag_e']] - lt[g['tag_e']], self.lat[g['ci']])
        en = g['req'] + (open_lat - self.unc_s[g['ci']])[:, None]                         # (n, 2C)
        a = self.amax[self.k_to[k], rf, :C2]
        r = req[k].clone()
        r[:, :C2] = torch.minimum(r[:, :C2], torch.maximum(en, a))
        out = req.clone()
        out[k] = r
        return out

    def _apply_latch(self, amax, amin, smax, smin, key):
        """Write the pseudo rows of the latch D -> Q arcs of stage `key` (in place), see _latch_prepare."""
        g = self._lq_at.get(key)
        if g is None:
            return
        NT, C2 = self.NT, 2 * len(self.clocks)
        A = amax.view(-1, 2, NT); Am = amin.view(-1, 2, NT)
        S = smax.view(-1, 2); Sm = smin.view(-1, 2)
        D, E, rows = g['D'], g['E'], g['rows']
        lt = self.launch_t
        lat_i = self.lat[g['ci']]
        open_lat = torch.where(g['prop'], Am[E, g['oe'], g['tag_e']] - lt[g['tag_e']], lat_i)
        close_lat = torch.where(g['prop'], Am[E, g['ce'], g['tag_c']] - lt[g['tag_c']], lat_i)
        if len(self.k_lib):
            kx = g['kidx']
            cslew = torch.where(g['prop'], Sm[E, g['ce']], self.k_cslew[kx])
            margin = torch.stack([self._lookup(self.k_lib[kx], rf, S[D, rf], cslew) for rf in (0, 1)], 1)
            margin = torch.where(g['has_k'][:, None] & torch.isfinite(margin), margin, torch.zeros_like(margin))
        else:
            margin = torch.zeros(len(D), 2, device=self.dev)
        en_arr = g['req'] + (open_lat - self.unc_s[g['ci']])[:, None]                    # (n, 2C)
        maxb = g['pulse'][:, None] - (open_lat - close_lat)[:, None] - margin           # (n, 2)
        a = A[D, :, :C2]                                                                 # (n, 2, 2C)
        borrow = a - en_arr[:, None, :]
        req = torch.where(borrow <= maxb[:, :, None], a, en_arr[:, None, :] + maxb[:, :, None])
        v = torch.where((borrow > 0) & torch.isfinite(a), req + g['sh'][:, None, :], torch.full_like(a, -INF))
        q = v.amax(2)                                                                    # (n, 2): per D transition
        out = torch.full((len(D), 2, NT), -INF, device=self.dev)
        out.scatter_(2, g['tag_e'][:, None, None].expand(-1, 2, 1), q[:, :, None])
        A.index_copy_(0, rows, out)
        Am.index_fill_(0, rows, INF)
        S.index_copy_(0, rows, S[D]); Sm.index_copy_(0, rows, Sm[D])

    def _apply_lat(self, amax, amin, key):
        """Write the pin clock latencies assigned to stage `key` into the arrivals (in place)."""
        o = self._lat_at.get(key)
        if o is not None:
            ix, vx, jn, vn = o
            amax.view(-1)[ix] = vx
            amin.view(-1)[jn] = vn

    def _prepare_triton(self):
        """Per level, the int32 arrays of the fused stage kernel (attar.eval.timing.dmp_triton.stage)."""
        i32 = lambda x: x.to(torch.int32).contiguous()  # noqa: E731
        dev = self.dev

        def lev(lib, fi, t, orf, t0, tag, ea, en, s0, arr):
            return (i32(lib), i32(fi), i32(t), i32(orf), i32(self.pin_net[t]), t0.float().contiguous(), i32(tag),
                    i32(ea), i32(en), s0.float().contiguous(), i32(arr))
        self.tri_lev = []
        self._tri_src = []                                       # ('l' | 'c', selection index of each entry)
        self._tri_k = []                                         # the stage level of each entry (None: launches)
        if self.lc is not None:
            lib, to, orf, tag, t0, cks = self.lc
            self.tri_lev.append(lev(lib, torch.full_like(lib, -1), to, orf, t0, tag, *self.lc_ex, cks,
                                    torch.ones_like(lib)))
            self._tri_src.append(('l', self._lc_src))
            self._tri_k.append(None)
        for k, (cb, src) in enumerate(zip(self.cb_lev, self._cb_src)):
            if cb is not None:
                self._tri_k.append(k)
                lib, f, t_, orf, irf, ea, en, _ = cb
                fi, arr, nol = self._cb_fwd[k]
                z = torch.zeros(len(lib), device=dev)
                self.tri_lev.append(lev(lib, fi, t_, orf, z, torch.zeros_like(lib), ea, en, z,
                                        arr.to(torch.int32) | (nol.to(torch.int32) << 1)))
                self._tri_src.append(('c', src))
        self.tri_tables = (self.t_ix1.contiguous(), self.t_ix2.contiguous(), self.t_val.contiguous(), self.t_n32,
                           self.t_thr.contiguous())
        self.tri_sthr = self.sink_thr.contiguous()
        self.tri_nto = i32(self.n_to)

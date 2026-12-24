"""The timer's graph (attar.eval.timing.sta.Timer): Liberty tables and pin data, net and cell arcs, constants
(tie cells, `when` conditions), latch D -> Q arcs, levels, and the loop breaking of OpenSTA's levelization."""
import re

import numpy as np
import torch

from ... import _d2h
from ...io.distill import D_IN, D_INOUT, D_OUT
from . import ir as timing_mod
from .ir import (S_NEG, S_NON, S_POS, T_CLEAR, T_COMB, T_HOLD_F, T_HOLD_R, T_PRESET, T_SETUP_F, T_SETUP_R,
                 T_TRISTATE)
from .tables import _default_thresholds, _stack_tables


class GraphMixin:
    """The timer's graph: tables, pin data, arcs, constants, levels (attar.eval.timing.sta.Timer)."""

    def _set_tables(self, t, tmin):
        """The Liberty arcs' tables on the device (Late, then an Early library's: the min analysis reads Liberty arc a at
        a + lmin; the arcs line up one to one, ir.ALIGN; lmin = 0: one library for both analyses) and their driver
        thresholds per output transition."""
        T = lambda x: torch.as_tensor(np.asarray(x), device=self.dev)  # noqa: E731
        dflt = _default_thresholds(self.info)
        self._a_master = t['a_master'].astype(np.int64)            # (attar.eval.timing.inplace: Liberty arcs per master)
        self.t_ix1, self.t_ix2 = T(t['a_ix1']), T(t['a_ix2'])
        self.t_thr = T(t['a_thr']) if 'a_thr' in t else T(np.tile(dflt, (len(t['a_master']), 1, 1)))
        self.t_val, self.t_n = T(t['a_val']), T(t['a_n'].astype(np.int64))
        self.n_lib, self.lmin = len(t['a_master']), 0
        self._masters = tuple(self.d.names['masters'])           # (Timer.resized: the arrays' version)
        if tmin is not None:
            thr_e = T(tmin['a_thr']) if 'a_thr' in tmin else T(np.tile(dflt, (len(tmin['a_master']), 1, 1)))
            self.t_ix1, self.t_ix2, self.t_val = (_stack_tables(self.t_ix1, T(tmin['a_ix1'])),
                                                  _stack_tables(self.t_ix2, T(tmin['a_ix2'])),
                                                  _stack_tables(self.t_val, T(tmin['a_val'])))
            self.t_n = torch.cat([self.t_n, T(tmin['a_n'].astype(np.int64))])
            self.t_thr = torch.cat([self.t_thr, thr_e])
            self.lmin = self.n_lib

    @staticmethod
    def _net_arcs(pdir, p_net, E):
        """Per net its driver (the one output pin; -1: none or several), and the net arcs (driver, sink) of the nets
        with one, in sink order."""
        drv = np.full(E, -1, np.int64)
        is_drv = pdir == D_OUT
        nd = np.bincount(p_net[is_drv], minlength=E)
        one = nd == 1
        drv[p_net[is_drv & one[p_net]]] = np.nonzero(is_drv & one[p_net])[0]
        sink = (pdir == D_IN) | (pdir == D_INOUT) | (pdir == 3)
        sink &= ~is_drv & (drv[p_net] >= 0)
        n_to = np.nonzero(sink)[0]
        return drv, drv[p_net[n_to]], n_to

    @staticmethod
    def _net_arcs_dev(pdir, p_net, E):
        """_net_arcs on the device (pdir, p_net: tensors): (driver per net, net arc drivers, net arc sinks)."""
        is_drv = pdir == D_OUT
        one = torch.bincount(p_net[is_drv], minlength=E) == 1
        drv = torch.full((E,), -1, dtype=torch.long, device=p_net.device)
        m = is_drv & one[p_net]
        drv[p_net[m]] = torch.nonzero(m).flatten()
        sink = ((pdir == D_IN) | (pdir == D_INOUT) | (pdir == 3)) & ~is_drv & (drv[p_net] >= 0)
        n_to = torch.nonzero(sink).flatten()
        return drv, drv[p_net[n_to]], n_to

    def _set_graph(self, n_fr, n_to, p_net, loop_net, lev=None):
        """The timing graph from the instance arcs and their classification (_arcs_all, _arc_flags) and the net arcs
        (driver, sink; loop_net: the wires that break a loop): the selections c_*, l_*, k_* on the device, the levels
        (longest path; lev: given). (Timer.__init__; attar.eval.timing.inplace after a
        netlist edit.)"""
        dev, P = self.dev, self.P
        T = lambda x, dt=None: torch.as_tensor(np.asarray(x), device=dev, dtype=dt)  # noqa: E731
        lib_id, fr, to, atype, asense_lib = self._arcs_all
        f = self._arc_flags
        ck, launch, chk, asense = f['ck'], f['launch'], f['chk'], f['asense']
        self.n_fr, self.n_to = T(n_fr), T(n_to)
        self.n_net = T(p_net[n_to])
        sel = lambda m: (T(lib_id[m]), T(fr[m]), T(to[m]), T(asense[m]), T(atype[m]))  # noqa: E731
        self.c_lib, self.c_fr, self.c_to, self.c_sense, self.c_type = sel(ck)
        self.c_sense_lib = T(asense_lib[ck])
        self._lq_c = np.nonzero(f['lq'][ck])[0]                  # c-selection indices of the clocked latch D -> Q arcs
        self.c_arr = T(f['arr'][ck])
        self.l_lib, self.l_fr, self.l_to, self.l_sense, self.l_type = sel(launch)
        self.k_lib, self.k_fr, self.k_to, self.k_sense, self.k_type = sel(chk)
        # each selection's instance arcs (resized() writes new Liberty arcs through these)
        self._sel = {'c': np.nonzero(ck)[0], 'l': np.nonzero(launch)[0], 'k': np.nonzero(chk)[0]}
        # levels (Kahn) over net + combinational arcs (and the slew-only arcs)
        gn = ~loop_net                                   # (a disabled loop wire still loads its net)
        g_fr = np.concatenate([n_fr[gn], fr[ck]]); g_to = np.concatenate([n_to[gn], to[ck]])
        # latch D -> Q arcs: OpenSTA's levelization never follows them (Levelize::searchThru); here a cycle is broken
        # there first (with propagated clocks, a clock gating latch closes one: register clock -> Q -> ... -> latch
        # D -> Q -> gate enable -> gated clock tree -> register clock)
        if lev is None:
            lev, self.n_cycle_edges = self._levelize(P, g_fr, g_to,
                                                     prefer=np.concatenate([np.zeros(int(gn.sum()), bool), f['ldq'][ck]]),
                                                     dev=dev)
        self.level = lev
        self._g_edges = (g_fr, g_to, np.concatenate([to[launch], self._psrc]))   # graph and seeds (reachability)
        nl = lev[n_to]; cl = lev[to[ck]]
        self.n_lev = T(nl); self.c_lev = T(cl)
        self.max_level = int(max(nl.max(initial=0), cl.max(initial=0)))

    def _nonleaf_clock_nets(self, d, p_net, regclk):
        """Per net: USE CLOCK and no register clock pin on it (GlobalRouter::isNonLeafClock; LibertyPort::isRegClk:
        the from pin of a clock-to-output or latch-enable arc, regclk)."""
        from ...io.distill import N_CLOCK
        a = d.raw
        E = len(a['n_ptr']) - 1
        if 'n_flags' not in a or not ((a['n_flags'] & N_CLOCK) > 0).any():
            return np.zeros(E, bool)
        has_reg = np.zeros(E, bool)
        has_reg[p_net[regclk]] = True
        return ((a['n_flags'] & N_CLOCK) > 0) & ~has_reg

    @staticmethod
    def _pin_library(t, info, p_cell, p_mpin):
        """Per pin, from its master pin's Liberty data: capacitance (rise, fall; max and min analysis), the macro
        clock-tree path (min / max_clock_tree_path) and the input thresholds; set_load for output ports.
        Returns numpy (cap (P, 2), cap_min (P, 2), ctp (P, 2, 2), thresholds (P, 2, 4))."""
        P = len(p_cell)
        ok = p_mpin >= 0
        # pin capacitance (rise, fall): Liberty for cell pins, set_load for output ports
        cap = np.zeros((P, 2), np.float32)
        cap[ok] = t['mp_cap'][p_mpin[ok]]
        cap_min = cap.copy()
        if 'mp_cap_min' in t:
            cap_min[ok] = t['mp_cap_min'][p_mpin[ok]]
        loads = info.get('load', {})
        if loads:                                 # one lookup per pin (a mask per port was O(ports x pins))
            lv = np.full((int(p_cell.max()) + 1, 2), np.nan, np.float32)
            for c, v in loads.items():
                if int(c) < len(lv):
                    lv[int(c)] = v                # a scalar, or (rise, fall)
            hit = ~np.isnan(lv[p_cell, 0])
            cap[hit] = lv[p_cell[hit]]; cap_min[hit] = lv[p_cell[hit]]
        # macro clock pins: Liberty min / max_clock_tree_path; OpenSTA's ideal-clock capture time is the clock edge minus
        # the min value for setup checks and minus the max value for hold checks (launch unchanged)
        ctp = np.zeros((P, 2, 2), np.float32)
        if 'mp_ctp' in t:
            ctp[ok] = t['mp_ctp'][p_mpin[ok]]
        # thresholds of loads per pin (ports: the first library read)
        sthr = np.tile(_default_thresholds(info), (P, 1, 1))
        if 'mp_thr' in t:
            sthr[ok] = t['mp_thr'][p_mpin[ok]]
        return cap, cap_min, ctp, sthr

    def _pin_vias(self, d, info, rc, p_cell, p_mpin, io_mask, layers=None):
        """Per pin, the resistance between it and its net's estimated tree (EstimateParasitics::
        parasiticNodeConnectPins): with set_wire_rc on a layer and layer RC given, the vias from the pin's layer
        (a cell pin's LEF layer, a port's DEF layer) to the wire's first layer, one per cut layer, each its
        set_layer_rc -via value (at least 1e-3 ohm; insertViaResistances); else the average cut resistance of the
        routing layers for every pin (computeAverageCutResistance)."""
        P = len(p_cell)
        layers = layers or rc.get('signal_layers')
        if not layers or not (rc.get('layer') or rc.get('via')):
            return np.full(P, self.cut_res, np.float32)
        num = lambda name: int(re.sub(r'\D', '', name)) if re.search(r'\d', name or '') else None   # noqa: E731
        via = {num(v): r for v, r in rc.get('via', {}).items() if re.fullmatch(r'(?i)v(?:ia)?\d+', v)}
        tree = num(layers[0])
        def stack(k):
            if k is None or tree is None:
                return self.cut_res
            lo, hi = min(k, tree), max(k, tree)
            return sum(max(via.get(i, 0.0), 1e-6) for i in range(lo, hi)) if hi > lo else 1e-6
        names = d.names.get('layers') or []
        m_lay = d.raw['m_pin_layer'] if 'm_pin_layer' in d.raw else None
        lut = np.array([stack(num(n)) for n in names] + [self.cut_res], np.float32)   # per layer; last: unknown
        out = np.full(P, self.cut_res, np.float32)
        ok = p_mpin >= 0
        if m_lay is not None:
            ml = m_lay.astype(np.int64)[p_mpin[ok]]
            out[ok] = lut[np.where((ml >= 0) & (ml < len(names)), ml, len(names))]
        io_l = info.get('io_layer') or {}
        for p in np.nonzero(io_mask)[0]:
            l = io_l.get(str(int(p_cell[p])))
            if l is not None:
                out[p] = stack(num(l))
        return out

    def _constants(self, d, info, t, p_cell, p_mpin, pdir, p_net, n_ptr, c_master, fr, to, atype, lib_id, asense):
        """Constant propagation (OpenSTA's sim): nets driven by tie cells, then every output whose function is
        constant given its constant inputs. Then on the instances with constant inputs, OpenSTA's Sim::findDisabledEdges:
        an arc is off when the output's function, under the constants, does not depend on its input (functionSense
        none); its sense becomes the function's (positive / negative unate) where that is narrower than the arc's; a
        conditional arc is off when its `when` is 0 under the constants, the unconditional (default) arc between the
        same pins when another one's `when` is 1 (Sim::isDisabledCond). Returns (arcs to disable, arc senses).
        Sets self.const_net (net -> 0 / 1 / -1)."""
        from itertools import product
        from ...io.liberty import parse_function
        E = len(n_ptr) - 1
        self.const_net = cn = np.full(E, -1, np.int64)
        off = np.zeros(len(fr), bool)
        self.cond_off = np.zeros(len(fr), bool)          # off by a `when` condition under the constants
        asense = asense.copy()
        fdefs = info.get('functions') or {}
        if not fdefs:
            return off, asense
        names = [x for ps in d.names['master_pins'] for x in ps]
        funcs = {int(m): {pn: parse_function(f) for pn, f in fs.items()} for m, fs in fdefs.items()}
        o = np.argsort(p_cell, kind='stable'); cptr = np.searchsorted(p_cell[o], np.arange(len(c_master) + 1))
        pins_of = lambda c: o[cptr[c]:cptr[c + 1]]
        pin_memo, out_memo = {}, {}      # per instance: its pins; per (master, constant inputs): constant outputs
        ties = {}                        # per instance: {pin on a supply net: 1 / 0} (OpenSTA: a constant pin)
        def evaluate(c):
            """Constant outputs of instance c: {pin: value}, and {input pin name: its constant}."""
            pins = pin_memo.get(c)
            if pins is None:
                pins = pin_memo[c] = {names[p_mpin[p]]: p for p in pins_of(c) if p_mpin[p] >= 0}
            known = {n: int(cn[p_net[p]]) for n, p in pins.items() if cn[p_net[p]] >= 0 and pdir[p] != D_OUT}
            known.update(ties.get(c, ()))
            key = (int(c_master[c]), tuple(sorted(known.items())))
            res = out_memo.get(key)
            if res is None:
                res = {}
                for pn, (vs, f) in funcs.get(key[0], {}).items():
                    unk = [v for v in vs if v not in known]
                    if len(unk) > 12:
                        continue
                    vals = {f(dict(known, **dict(zip(unk, bits)))) for bits in product((0, 1), repeat=len(unk))}
                    if len(vals) == 1:
                        res[pn] = vals.pop()
                out_memo[key] = res
            return {pins[pn]: v for pn, v in res.items() if pn in pins}, known, pins
        # seeds: tie cells (an output function without variables), instances with pins on a supply net
        queue = []
        touched = set()
        for c, k, v in zip(*(d.raw.get(x, ()) for x in ('tie_cell', 'tie_mpin', 'tie_val'))):
            ties.setdefault(int(c), {})[names[k]] = int(v)
        for c in ties:
            res, _, _ = evaluate(c); touched.add(c)
            for p, v in res.items():
                if cn[p_net[p]] < 0:
                    cn[p_net[p]] = v; queue.append(p_net[p])
        for m, fs in funcs.items():
            if all(not vs for vs, _ in fs.values()):
                for c in np.nonzero(c_master == m)[0]:
                    res, _, _ = evaluate(c)
                    for p, v in res.items():
                        if cn[p_net[p]] < 0:
                            cn[p_net[p]] = v; queue.append(p_net[p])
        while queue:
            n = queue.pop()
            for p in range(n_ptr[n], n_ptr[n + 1]):
                if pdir[p] == D_OUT or p_mpin[p] < 0:
                    continue
                c = int(p_cell[p]); touched.add(c)
                res, _, _ = evaluate(c)
                for q, v in res.items():
                    if cn[p_net[q]] < 0:
                        cn[p_net[q]] = v; queue.append(p_net[q])
        if not touched:
            return off, asense
        # conditional arcs: `when` per Liberty arc, and per (master, from, to) the conditions of its arcs
        whens = {int(k): parse_function(v) for k, v in (info.get('arc_when') or {}).items()}
        conds = {}
        for k, w in whens.items():
            conds.setdefault((int(t['a_master'][k]), int(t['a_from'][k]), int(t['a_to'][k])), []).append(w)
        def value(expr, known):
            """An expression under the constants: 0 / 1, or -1 when it depends on a non-constant pin."""
            mk = (id(expr), tuple(sorted(known.items())))
            if mk not in val_memo:
                val_memo[mk] = _value(expr, known)
            return val_memo[mk]
        val_memo, sense_memo = {}, {}   # per (expression | master, output, input; constant inputs)
        def _value(expr, known):
            vs, f = expr
            unk = [v for v in vs if v not in known]
            if len(unk) > 12:
                return -1
            vals = {f(dict(known, **dict(zip(unk, bits)))) for bits in product((0, 1), repeat=len(unk))}
            return vals.pop() if len(vals) == 1 else -1
        # arcs of the touched instances
        comb = np.isin(atype, (T_COMB, T_TRISTATE))
        acell = p_cell[fr]
        cand = np.nonzero(comb & np.isin(acell, list(touched)))[0]
        cache = {}
        n_sense = 0
        for a in cand:
            c = int(acell[a])
            if c not in cache:
                cache[c] = evaluate(c)
            res, known, pins = cache[c]
            y, x = to[a], fr[a]
            # Sim::isDisabledCond (kept apart: OpenROAD's delay calculation skips these arcs too, see __init__)
            k = int(lib_id[a])
            if k in whens:
                self.cond_off[a] = value(whens[k], known) == 0
            else:
                key = (int(t['a_master'][k]), int(t['a_from'][k]), int(t['a_to'][k]))
                self.cond_off[a] = any(value(w, known) == 1 for w in conds.get(key, ()))
            if cn[p_net[y]] >= 0 or y in res:
                off[a] = True; continue
            xn = names[p_mpin[x]]
            if xn in known:
                off[a] = True; continue
            fn = funcs.get(int(c_master[c]), {}).get(names[p_mpin[y]])
            if fn is not None:
                mk = (int(c_master[c]), names[p_mpin[y]], xn, tuple(sorted(known.items())))
                if mk not in sense_memo:
                    vs, f = fn
                    unk = [v for v in vs if v not in known and v != xn]
                    inc = dec = None
                    if len(unk) <= 12:
                        inc = dec = True
                        for bits in product((0, 1), repeat=len(unk)):
                            e = dict(known, **dict(zip(unk, bits)))
                            f0, f1 = f(dict(e, **{xn: 0})), f(dict(e, **{xn: 1}))
                            inc &= f1 >= f0; dec &= f1 <= f0
                    sense_memo[mk] = (inc, dec)
                inc, dec = sense_memo[mk]
                if inc is not None:
                    if inc and dec:                                # functionSense none: no dependence
                        off[a] = True; continue
                    if inc != dec:                             # positive / negative unate under the constants
                        s_sim = S_POS if inc else S_NEG
                        if asense[a] == S_NON:
                            asense[a] = s_sim; n_sense += 1
                        elif asense[a] != s_sim:               # the arc's transitions are all excluded
                            off[a] = True; continue
            off[a] = self.cond_off[a]
        self.n_const_nets = int((cn >= 0).sum()); self.n_disabled_arcs = int(off.sum()); self.n_sim_sense = n_sense
        return off, asense

    @staticmethod
    def _latch_d_to_q(d, t, lib_id, atype):
        """Per instance arc: a latch D -> Q arc, as OpenSTA's LibertyBuilder (a combinational arc into an output whose
        function is a latch's state variable, from a pin of the latch's data_in)."""
        import re
        names = d.names
        m_ptr = d.raw['m_pin_ptr'].astype(np.int64)
        fdefs = timing_mod.arrays(d)[1]
        seqs = {}
        if 'library' in d.manifest:                   # the timer's own library chain (no 'library' fact needed)
            for L in timing_mod.chain(d.path, d.manifest):
                for cn, v in (L.meta.get('sequentials') or {}).items():
                    seqs.setdefault(cn, v)
        if not seqs:                                  # timing.safetensors designs: no sequential data, no latch arcs
            return np.zeros(len(lib_id), bool)
        tok = lambda e: set(re.findall(r'[A-Za-z_][A-Za-z0-9_\[\]]*', e or ''))  # noqa: E731
        lib_dq = np.zeros(len(t['a_master']), bool)
        for a in np.nonzero(t['a_type'] == T_COMB)[0]:
            m = int(t['a_master'][a])
            sq = [q for q in (seqs.get(names['masters'][m]) or {}).get('seq', []) if q['kind'] in ('latch', 'latch_bank')]
            if not sq:
                continue
            pins = names['master_pins'][m]
            fp, tp = pins[int(t['a_from'][a]) - m_ptr[m]], pins[int(t['a_to'][a]) - m_ptr[m]]
            tf = tok((fdefs.get(str(m)) or {}).get(tp))
            lib_dq[a] = any(fp in tok(q['data']) and tf & set(q['vars']) for q in sq)
        return lib_dq[lib_id] & (atype == T_COMB)

    @staticmethod
    def _levels_dev(P, fr, to, dev):
        """Longest-path levels (Kahn by layers) on the device, or None when a cycle is left (_levelize breaks it)."""
        fr, to = torch.as_tensor(fr, device=dev), torch.as_tensor(to, device=dev)
        indeg = torch.bincount(to, minlength=P)
        o = torch.sort(fr, stable=True)[1]
        t2 = to[o]
        ptr = torch.searchsorted(fr[o], torch.arange(P + 1, device=dev))
        lev = torch.zeros(P, dtype=torch.long, device=dev)
        cur = torch.nonzero(indeg == 0).flatten()
        seen, k = 0, 0
        while len(cur):
            seen += len(cur)
            lev[cur] = k
            lo = ptr[cur]
            rep = ptr[cur + 1] - lo
            tot = int(rep.sum())
            if not tot:
                break
            ei = torch.repeat_interleave(lo - torch.cumsum(rep, 0) + rep, rep, output_size=tot) + \
                torch.arange(tot, device=dev)
            cand, cnt = torch.unique(t2[ei], return_counts=True)
            indeg[cand] -= cnt
            cur = cand[indeg[cand] == 0]
            k += 1
        return _d2h.numpy(lev) if seen == P else None

    @staticmethod
    def _levelize(P, fr, to, prefer=None, dev=None):
        """Longest-path levels of a DAG (Kahn by layers). Edges inside cycles are dropped (count returned): those
        marked prefer first (latch D -> Q arcs, as OpenSTA's levelization), the rest only if cycles remain. dev: try
        on that device first (the same levels)."""
        if dev is not None and dev.type == 'cuda':
            lev = GraphMixin._levels_dev(P, fr, to, dev)
            if lev is not None:
                return lev, 0
        dropped = 0
        while True:
            indeg = np.bincount(to, minlength=P)
            o = np.argsort(fr, kind='stable'); f2, t2 = fr[o], to[o]
            ptr = np.searchsorted(f2, np.arange(P + 1))
            lev = np.zeros(P, np.int64)
            done = np.zeros(P, bool)
            cur = np.nonzero(indeg == 0)[0]
            k = 0
            while len(cur):
                done[cur] = True; lev[cur] = k
                lo, hi = ptr[cur], ptr[cur + 1]
                rep = hi - lo
                if rep.sum() == 0:
                    break
                ei = np.repeat(lo - np.cumsum(rep) + rep, rep) + np.arange(rep.sum())
                nx = t2[ei]
                cand, cnt = np.unique(nx, return_counts=True)
                indeg[cand] -= cnt                             # np.subtract.at(indeg, nx, 1), without ufunc.at
                cur = cand[indeg[cand] == 0]
                k += 1
            if done.all():
                return lev, dropped
            bad = ~done[to] & ~done[fr]
            if prefer is not None and bool((bad & prefer).any()):
                bad &= prefer
            else:
                bad = GraphMixin._back_edges(P, fr, to, bad)
            dropped += int(bad.sum())
            fr, to = fr[~bad], to[~bad]
            if prefer is not None:
                prefer = prefer[~bad]

    @staticmethod
    def _loop_edges(P, n_fr, n_to, fr, to, atype, ldq, p_cell, p_mpin):
        """The edges OpenSTA's levelization disables to break combinational loops (Levelize::findBackEdges,
        findCycleBackEdges): (per instance arc, per net edge) masks. Its depth-first search is replayed in its order:
        the roots (no fanin) by vertex id, i.e. instance (DEF component) order then the instance's pins in LEF order,
        ports last; a vertex's out edges newest first (Graph::makeEdge prepends): a driver's wires to its net's ports
        then to its instance pins in reverse DEF order (definNet::end leaves a net's pins in DEF order, the wires are
        made in that order, the ports' after), an instance pin's arcs in reverse Liberty order. The graph: wires and every instance arc but timing checks,
        latch D -> Q and preset / clear (Levelize::searchThru). Only run when there is a cycle. (Under 100 roots
        OpenSTA sorts them by name: not replayed.)"""
        from scipy.sparse import coo_matrix
        from scipy.sparse.csgraph import connected_components
        keep = ~np.isin(atype, (T_SETUP_R, T_HOLD_R, T_SETUP_F, T_HOLD_F, T_PRESET, T_CLEAR)) & ~ldq
        ia = np.nonzero(keep)[0]
        NN = len(n_fr)
        e_fr = np.concatenate([n_fr, fr[ia]]); e_to = np.concatenate([n_to, to[ia]])
        loop_arc = np.zeros(len(fr), bool); loop_net = np.zeros(NN, bool)
        g = coo_matrix((np.ones(len(e_fr)), (e_fr, e_to)), shape=(P, P)).tocsr()
        _, comp = connected_components(g, directed=True, connection='strong')
        if np.bincount(comp).max(initial=0) < 2 and not (e_fr == e_to).any():
            return loop_arc, loop_net
        # out edges in OpenSTA's iteration order
        is_port = p_mpin < 0
        k1 = np.concatenate([np.zeros(NN, np.int64), np.ones(len(ia), np.int64)])           # wires first
        k2 = np.concatenate([(~is_port[n_to]).astype(np.int64), np.zeros(len(ia), np.int64)])
        k3 = np.concatenate([-n_to.astype(np.int64), -ia.astype(np.int64)])
        o = np.lexsort((k3, k2, k1, e_fr))
        e_fr, e_to = e_fr[o], e_to[o]
        eid = np.arange(len(o))[o]                                   # the edge's index in (net edges, kept arcs)
        ptr = np.searchsorted(e_fr, np.arange(P + 1))
        rank = np.empty(P, np.int64); rank[np.lexsort((p_mpin, p_cell))] = np.arange(P)
        indeg = np.bincount(e_to, minlength=P); outdeg = np.diff(ptr)
        roots = np.nonzero((indeg == 0) & (outdeg > 0))[0]
        roots = roots[np.argsort(rank[roots], kind='stable')]
        visited = np.zeros(P, bool); on_path = np.zeros(P, bool)
        back = []
        ptr_l, to_l = ptr.tolist(), e_to.tolist()

        def dfs(stack):
            while stack:
                v, k = stack[-1]
                if k < ptr_l[v + 1]:
                    stack[-1] = (v, k + 1)
                    w = to_l[k]
                    if not visited[w]:
                        visited[w] = True; on_path[w] = True
                        stack.append((w, ptr_l[w]))
                    elif on_path[w]:
                        back.append(k)
                else:
                    stack.pop(); on_path[v] = False
        # every root is pushed (and on the path) at the start: the search starts from the last one (findBackEdges)
        for v in roots.tolist():
            visited[v] = True; on_path[v] = True
        dfs([(v, ptr_l[v]) for v in roots.tolist()])
        # cycles no root reaches (findCycleBackEdges): a search from each vertex left (its start vertex not flagged)
        left = np.nonzero(~visited)[0]
        for v in left[np.argsort(rank[left], kind='stable')].tolist():
            dfs([(v, ptr_l[v])])
        b = eid[np.asarray(back, np.int64)] if back else np.zeros(0, np.int64)
        loop_net[b[b < NN]] = True
        loop_arc[ia[b[b >= NN] - NN]] = True
        return loop_arc, loop_net

    @staticmethod
    def _back_edges(P, fr, to, cand):
        """The edges that close cycles (OpenSTA's Levelize::findBackEdges: a depth-first search, every edge to a pin
        on the current path is a disabled loop edge), searched inside each strongly connected component of the
        candidate edges cand only: the rest of the graph stays. The search starts at the component's pins entered from
        outside it (then the others), in pin order: OpenSTA's order (roots by name, the network's edge order) is not
        reproduced, so the edge cut in a loop can differ."""
        from scipy.sparse import coo_matrix
        from scipy.sparse.csgraph import connected_components
        ci = np.nonzero(cand)[0]
        g = coo_matrix((np.ones(len(ci)), (fr[ci], to[ci])), shape=(P, P)).tocsr()
        _, comp = connected_components(g, directed=True, connection='strong')
        size = np.bincount(comp, minlength=comp.max() + 1)
        inner = ci[(comp[fr[ci]] == comp[to[ci]]) & (size[comp[fr[ci]]] > 1)]
        o = np.argsort(fr[inner], kind='stable'); inner = inner[o]
        f2 = fr[inner]; t2 = to[inner]
        nodes = np.unique(f2)
        ptr = {int(v): (int(a), int(b)) for v, a, b in zip(nodes, np.searchsorted(f2, nodes),
                                                             np.searchsorted(f2, nodes, side='right'))}
        entered = set(to[~((comp[fr] == comp[to]) & (size[comp[to]] > 1))].tolist())
        starts = sorted(nodes.tolist(), key=lambda v: (v not in entered, v))
        visited, on_path = set(), set()
        back = np.zeros(len(fr), bool)
        for s0 in starts:
            if s0 in visited:
                continue
            visited.add(s0); on_path.add(s0)
            stack = [(s0, ptr[s0][0])]
            while stack:
                v, k = stack[-1]
                hi = ptr.get(v, (0, 0))[1]
                if k < hi:
                    stack[-1] = (v, k + 1)
                    w = int(t2[k])
                    if w not in visited:
                        visited.add(w); on_path.add(w)
                        stack.append((w, ptr.get(w, (0, 0))[0]))
                    elif w in on_path:
                        back[inner[k]] = True
                else:
                    stack.pop(); on_path.discard(v)
        return back

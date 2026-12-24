"""Static timing analysis on the GPU or the CPU: the 'sta' capability (needs the 'timing' fact, see attar.eval.timing.ir).
A port of OpenSTA's algorithms: the same numbers as OpenSTA after OpenROAD's estimate_parasitics, bit for bit on the
CPU and the GPU (docs/validation).

Graph: a node per pin and transition (rise, fall); net arcs (driver -> sink) and cell arcs (one per Liberty timing arc
and instance); constants (tie cells, `when` conditions) propagated; combinational loops broken where OpenSTA's
levelization breaks them. Arrivals are kept per tag (launching clock, launching edge), so setup and hold use OpenSTA's
edge relationships between any two clocks.
Clocks: ideal (a register clock pin sees its clock's edge plus the ideal latency; slew set_clock_transition, else 0)
or propagated through the clock network (Design.propagate_clocks), with CRPR (attar.eval.timing.crpr).
Delays: NLDM tables, bilinear with linear extrapolation (OpenSTA's rule), at the effective capacitance of the driver's
pi model (OpenSTA's DmpCeff: attar.eval.timing.dmp; on the GPU the fused kernels of dmp_triton, on the CPU the C++ of
csrc/dmp_core.h).
Wires: parasitics='placement' is OpenROAD's estimate_parasitics -placement: per net its Steiner tree (pdr::primDijkstra,
alpha 0.3), a pi segment per branch (set_wire_rc -signal / -clock), each pin at OpenROAD's location (the mean of its
LEF rectangles' centers, _pin_setup) behind its via resistance; reduced as OpenSTA does to the driver's pi model and
every sink's Elmore delay. parasitics='global_routing': the RC of global routes (attar.eval.timing.grpar), as
estimate_parasitics -global_routing.
Path delays: set_max_delay -from / -to. Recovery / removal checks are setup / hold checks (as OpenSTA's). Latches: data
passes D -> Q while the enable is open (time borrowing, OpenSTA's Latches) in the max analysis, and a latch D's setup
required time is OpenSTA's (the opening, the arrival while borrowing, or the closing less max borrow); the min analysis
passes nothing through a latch. What an SDC asks that is not modeled (other path exceptions, generated clocks, ...) is
listed by TimingResult.limitations and makes summary()['exact'] False.
"""
import os
import time
import warnings

import numpy as np
import torch

from ... import _d2h
from . import ir as timing_mod
from .ir import S_NEG, T_COMB, T_FALL_EDGE, T_HOLD_F, T_HOLD_R, T_RISE_EDGE, T_SETUP_F, T_SETUP_R, T_TRISTATE
# the timer's parts (Timer is assembled from them below); every name stays importable from here
from .clocks import _latch_relationships, _relationships  # noqa: F401
from .graph import GraphMixin
from .prepare import PrepareMixin
from .propagate import PropagateMixin
from .result import TIMING_DATA_VERSION, CriticalPaths, TimingData, TimingResult  # noqa: F401
from .tables import INF, LN9, STATE, _default_thresholds, _stack_tables, arc_eval, load_eval, nldm  # noqa: F401
from .wires import SIDE_D, TREE_BUCKETS, TREE_CHUNK, WiresMixin, tree_elmore, tree_plan  # noqa: F401

warnings.filterwarnings('ignore', message='index_reduce')     # torch marks index_reduce beta; it is what we need


_NOTICED = False


def _first_compile_notice():
    """Say so when the GPU timer's Triton kernels are not compiled on this machine yet: the first run compiles them
    (about two minutes on an RTX 3080 Ti) into Triton's cache, and later runs, in any process, reuse them."""
    global _NOTICED
    if _NOTICED:
        return
    _NOTICED = True
    probe = 'attar_cache_probe'
    try:                    # where Triton keeps its kernels, as Triton resolves it (its setting, else its default)
        from triton.runtime.cache import FileCacheManager
        made = FileCacheManager(probe).cache_dir               # Triton creates <cache>/<probe>: removed again
        cache = os.path.dirname(made)
        try:
            os.rmdir(made)
        except OSError:
            pass
    except Exception:  # noqa: BLE001
        cache = os.path.join(os.path.expanduser('~'), '.triton', 'cache')
    if not os.path.isdir(cache) or not [e for e in os.listdir(cache) if e != probe]:
        print('attar.eval.timing: first GPU timing run on this machine: compiling its Triton kernels (a couple of minutes, '
              'once; cached in %s; a fresh machine such as a new Colab runtime compiles again unless TRITON_CACHE_DIR '
              'and TORCHINDUCTOR_CACHE_DIR point to a folder it keeps)' % cache, flush=True)


# The timer's structures over its levels and stages (the GPU run, the GPU sweep's index, required times, graph()):
# after a netlist edit followed in place by the CPU engine (attar.eval.timing.inplace.update_light) they are dropped, and
# reading any of them rebuilds the timer from the design (Timer._materialize) and runs it in full first.
HEAVY = frozenset((
    '_g_edges', '_lq_c', '_sel', 'c_arr', 'c_fr', 'c_lev', 'c_lib', 'c_sense', 'c_sense_lib', 'c_to', 'c_type', 'l_fr',
    'l_lib', 'l_sense', 'l_to', 'l_type', 'level', 'max_level', 'n_lev',                                  # _set_graph
    '_cb_src', '_lc_lat', '_lc_src', 'cb_lev', 'in_ix_max', 'in_ix_min', 'in_sl_n', 'in_sl_p', 'in_sl_v', 'in_v_max',
    'in_v_min', 'lc', 'lc_ex', 'pa',                                                                 # _prepare_static
    '_tri_k', '_tri_src', 'tri_lev', 'tri_nto', 'tri_sthr', 'tri_tables',                           # _prepare_triton
    '_cb_fwd', '_lat_pins', '_ld_lc', '_ld_lev',                              # _latch_prepare, pin latencies, loads
    '_arc_cell', '_arc_flags', '_arcs_all', 'cond_off',                                           # the instance arcs
    '_rec', '_pa_w'))                                                                          # the last full run's

class Timer(GraphMixin, WiresMixin, PrepareMixin, PropagateMixin):
    """Build once per design (graph, levels, constraints); run() times a placement."""

    def _min_arrays(self, d, t):
        """The Early library's arrays for the min analysis (timing_mod.arrays_min), checked to line up arc for arc
        with the Late ones in t; None without one (or, with a limitation, when they do not line up)."""
        tmin = timing_mod.arrays_min(d)
        if tmin is None:
            return None
        if not all(np.array_equal(t[k], tmin[k]) for k in timing_mod.ALIGN):
            self._limit('the Early library does not line up with the Late one arc for arc: hold uses the Late one')
            return None
        return tmin

    def _limit(self, msg):
        """A way this timer differs from OpenSTA on the design's inputs: warned, and listed in TimingResult.limitations
        (summary()['exact'] is False)."""
        if msg not in self.limitations:                 # once, however often the timer is prepared again
            self.limitations.append(msg)
            warnings.warn('attar.eval.timing.sta: ' + msg, stacklevel=3)

    def release(self, why):
        """Drop everything the timer holds (tables, buffers, CUDA graphs: their GPU memory goes back before the next
        timer is built). The timer can no longer run; anything that still holds it (a TimingResult) gets `why`."""
        self.__dict__.clear()
        self._stale = why

    def resized(self, cells):
        """Update the timer in place after Design.resize swapped `cells` to other masters (attar.eval.timing.sizing): the
        graph, its levels and the CUDA graph stay; each instance arc points to its new master's Liberty arc and every
        pin takes its new master pin's data (capacitance, thresholds, clock-tree path, via resistance, location).
        Returns False, leaving the timer unchanged, where that is not enough and a new timer must be built: a master
        the design had no tables for yet (the tables grow), or new masters whose arcs do not line up one to one with
        the old ones (pins, type, sense, when, which tables exist)."""
        if self.parasitics != 'placement' or getattr(self, '_sel', None) is None:
            return False
        d = self.d
        a = d.raw
        t, functions, arc_when = timing_mod.arrays(d)
        if tuple(d.names['masters']) != self._masters or len(t['a_master']) != self.n_lib:
            return False                                # a master new to the design: its tables are not on the
            #                                             device. The arrays hold every master of the design
            #                                             (ir._used_masters), a function of the master list: the
            #                                             same list (compared whole, not trusted to only grow), the
            #                                             same arc ids
        tmin = self._min_arrays(d, t) if self.lmin else None
        lib_id, fr, to, atype, asense_lib = self._arcs_all
        cells = np.unique(np.asarray(cells, np.int64))
        p_cell = self.p_cell_np
        is_cell = np.zeros(int(p_cell.max()) + 1, bool); is_cell[cells] = True
        pos = np.nonzero(is_cell[self._arc_cell])[0]
        p_mpin = a['p_mpin'].astype(np.int64)
        c_master = a['c_master'].astype(np.int64)
        am = t['a_master'].astype(np.int64)
        a_from, a_to = t['a_from'].astype(np.int64), t['a_to'].astype(np.int64)
        when = lambda lid: arc_when.get(str(int(lid)), '')        # noqa: E731
        tab = lambda lid: tuple((t['a_n'][lid] > 0).ravel().tolist())   # noqa: E731
        # the new masters' arcs on each cell's pins, as the build makes them
        pins = np.nonzero(is_cell[p_cell] & (p_mpin >= 0))[0]
        pin_at = {(int(p_cell[p]), int(p_mpin[p])): int(p) for p in pins}
        lib_order = np.argsort(am, kind='stable')
        lib_start = np.searchsorted(am[lib_order], np.arange(int(am.max(initial=-1)) + 2))
        new = {}
        for c in cells.tolist():
            m = int(c_master[c])
            for lid in lib_order[lib_start[m]:lib_start[m + 1]].tolist():
                f, g = pin_at.get((c, int(a_from[lid]))), pin_at.get((c, int(a_to[lid])))
                if f is None or g is None:
                    continue
                key = (f, g, int(t['a_type'][lid]), int(t['a_sense'][lid]), when(lid), tab(lid))
                new.setdefault(key, []).append(lid)
        old = {}
        for i in pos.tolist():
            key = (int(fr[i]), int(to[i]), int(atype[i]), int(asense_lib[i]), when(lib_id[i]), tab(lib_id[i]))
            old.setdefault(key, []).append(i)
        if {k: len(v) for k, v in old.items()} != {k: len(v) for k, v in new.items()}:
            return False                                # the arcs do not line up: the graph would change
        lib_new = lib_id.copy()
        for k, ii in old.items():
            lib_new[ii] = new[k]
        changed = np.zeros(len(lib_id), bool)
        changed[pos[lib_new[pos] != lib_id[pos]]] = True
        # every device copy of an instance arc's Liberty arc, in place (the CUDA graph keeps reading the same tensors)
        inst = {s: self._sel[s] for s in ('c', 'l', 'k')}

        def write(tensor, src):                         # tensor[i] = new Liberty arc of instance arc src[i]
            hit = np.nonzero(changed[src])[0]
            if len(hit):
                tensor[torch.as_tensor(hit, device=self.dev)] = torch.as_tensor(lib_new[src[hit]], device=self.dev,
                                                                                 dtype=tensor.dtype)
        write(self.c_lib, inst['c']); write(self.l_lib, inst['l']); write(self.k_lib, inst['k'])
        if self.lc is not None:
            write(self.lc[0], inst['l'][self._lc_src])
        for cb, src in zip(self.cb_lev, self._cb_src):
            if cb is not None:
                write(cb[0], inst['c'][src])
        for lv, (s, src) in zip(getattr(self, 'tri_lev', ()), getattr(self, '_tri_src', ())):
            write(lv[0], inst[s][src])
        self._arcs_all = (lib_new, fr, to, atype, asense_lib)
        self.info['functions'], self.info['arc_when'] = functions, arc_when
        # the pins' Liberty data, via resistance and location
        info = self.info
        cap, cap_min, ctp, sthr = self._pin_library(t, info, p_cell, p_mpin)
        if tmin is not None:
            cap_min = self._pin_library(tmin, info, p_cell, p_mpin)[1]
        dev = self.dev
        self.pin_cap.copy_(torch.as_tensor(cap, device=dev)); self.pin_cap_min.copy_(torch.as_tensor(cap_min, device=dev))
        self.pin_ctp.copy_(torch.as_tensor(ctp, device=dev)); self.sink_thr.copy_(torch.as_tensor(sthr, device=dev))
        if len(self.k_lib):
            self.k_ctp_min.copy_(self.pin_ctp[self.k_fr, 0, self.k_crf]); self.k_ctp_max.copy_(self.pin_ctp[self.k_fr, 1, self.k_crf])
        rc = info.get('rc') or {}
        io_mask = np.isin(p_cell, a['io_cell']) if 'io_cell' in a else np.zeros(len(p_cell), bool)
        rv = self._pin_vias(d, info, rc, p_cell, p_mpin, io_mask)
        if self.net_clkrc.any() and rc.get('clock_layers'):
            rv_clk = self._pin_vias(d, info, rc, p_cell, p_mpin, io_mask, layers=rc['clock_layers'])
            rv = np.where(self.net_clkrc[d.p_net.cpu().numpy()], rv_clk, rv)
        self.pin_rvia.copy_(torch.as_tensor(rv, device=dev, dtype=self.pin_rvia.dtype))
        if self._iclk_pi is not None:
            from .drv import SegSum
            tot = SegSum(d.p_net, self.ev.E)(torch.cat([self.pin_cap, self.pin_cap_min], 1))
            self._iclk_pi.copy_(torch.stack([tot, torch.zeros_like(tot), torch.zeros_like(tot)], -1))
        self._pin_setup()                               # locations (the master's pin rectangles), into ev.off in place
        self._mp_names = None; self._sink_drv = None
        self._drv = None                                # (the DRV limits and fanout loads: the old master pins')
        self._power = None                              # its functions and tables are the old masters' (OpenSTA:
        self._inc_full = True                           # replaceEquivCellAfter -> Power::powerInvalid); the arcs'
        self._inc = None                                # tables changed: the next run is a full one, and the
        self._cpu = None                                # incremental indices (copies of the arcs) are made again
        return True

    def __getattr__(self, name):
        stale = self.__dict__.get('_stale')
        if stale is not None:
            raise RuntimeError('this timing result is stale: %s since; time the design again (d.timing())' % stale)
        if name in HEAVY and self.__dict__.get('_heavy_stale'):
            if self.__dict__.get('_in_update'):
                raise RuntimeError('attar.eval.timing: %s read during an in-place update' % name)
            self._materialize()
            self._prefer_full = True                    # (the levels are read between edits: later edits keep them)
            return getattr(self, name)
        raise AttributeError(name)

    def _materialize(self, run=True):
        """Build the timer again from the design (its levels and stages: HEAVY), keeping its identity (results that
        hold it stay valid: same netlist), and run it in full at the last placement (run: the state then matches
        the CPU engine's bit for bit)."""
        d, args = self.d, self._init_args
        keep = {k: self.__dict__[k] for k in ('_gen', '_state_ver', '_inc_t', '_prefer_full') if k in self.__dict__}
        pos, timed = self.__dict__.get('_last_pos'), self.__dict__.get('_timed', False)
        if pos is not None and len(pos) < len(d.pos):      # (a netlist edit since added cells: theirs from the design)
            pos = torch.cat([pos, d.pos[len(pos):].to(pos)])
        self.__dict__.clear()
        self.__init__(d, **args)
        self.__dict__.update(keep)
        self._state_ver = keep.get('_state_ver', 0) + 1
        if run and timed:
            self.run(pos)

    def __init__(self, d, parasitics='placement', exact_trees=True, precision='double', routes=None, via_res=None):
        """parasitics: 'placement' (estimate_parasitics -placement: Steiner trees at the placement) or
        'global_routing' (estimate_parasitics -global_routing on `routes`, an attar.eval.route.GlobalRoutes; attar.eval.timing.grpar;
        via_res: per routing level l the cut resistance between l and l + 1 in kohm, where timing.json's set_layer_rc
        has no -via for it: OpenROAD then reads the LEF cut layer's; default: the routing fact's 'cut_res').
        exact_trees: every net that can carry a data arrival gets OpenROAD's tree on the host (attar.eval.timing.steiner_big,
        an exact port including its tie-breaks); False: the GPU kernel for nets up to 256 pins (faster; its ties
        differ from OpenROAD's on a few nets in 10^4), the host for larger ones.
        precision: the GPU delay model's, 'double' (OpenSTA's; float32 fails or drifts on strongly resistive nets),
        'retry' (float32, failing lanes in float64) or 'single'."""
        d.require('sta')
        self.d = d
        self._init_args = dict(parasitics=parasitics, exact_trees=exact_trees, precision=precision, routes=routes,
                               via_res=via_res)
        self.exact_trees = exact_trees
        self.precision = precision
        self.dev = dev = d.device
        self.parasitics = parasitics
        if parasitics not in ('placement', 'global_routing'):
            raise ValueError("parasitics: 'placement' or 'global_routing', not %r" % (parasitics,))
        if parasitics == 'global_routing' and routes is None:
            raise ValueError("parasitics='global_routing' needs routes= (attar.eval.route.GlobalRoutes)")
        self.routes, self.via_res = routes, via_res
        # timing.json with the design's in-memory changes (Design.set_timing, propagate_clocks, ideal_clocks)
        self.info = info = d._timing_info()
        # where this timer is known to differ from OpenSTA on these inputs (TimingResult.limitations)
        self.limitations = ['SDC command %s (%d) not applied' % (k, v) for k, v in sorted((info.get('unsupported') or {}).items())]
        # the cell data: from the design's library chain (bundle + local) or its timing.safetensors (attar.eval.timing.ir.arrays)
        t, info['functions'], info['arc_when'] = timing_mod.arrays(d)
        tmin = self._min_arrays(d, t)           # the min analysis's library (an Early library), or None: the same
        libs = [x.get('name', '') for x in (info.get('sources') or {}).get('lib') or []]
        if libs and all('_late' in x.lower() for x in libs) and tmin is None:
            self.limitations.append('hold checks use the Late library (the benchmark\'s Early library is not read)')
        a = d.raw
        T = lambda x, dt=None: torch.as_tensor(np.asarray(x), device=dev, dtype=dt)
        p_cell = a['p_cell'].astype(np.int64); p_mpin = a['p_mpin'].astype(np.int64)
        P = len(p_cell); self.P = P
        n_mp = len(t['mp_cap'])
        pdir = a['p_dir'].astype(np.int64) if 'p_dir' in a else np.full(P, 3)
        p_net = _d2h.numpy(d.p_net); n_ptr = a['n_ptr'].astype(np.int64)
        c_master = a['c_master'].astype(np.int64)
        m_ptr = a['m_pin_ptr'].astype(np.int64)

        ok = p_mpin >= 0
        cap, cap_min, ctp, sthr = self._pin_library(t, info, p_cell, p_mpin)
        if tmin is not None:                    # the min analysis's pin capacitances: the Early library's
            cap_min = self._pin_library(tmin, info, p_cell, p_mpin)[1]
        self.pin_cap, self.pin_cap_min = T(cap), T(cap_min)
        self.pin_ctp = T(ctp)

        # cell arcs: one per Liberty arc and instance of its master
        keys = np.where(ok, p_cell * n_mp + p_mpin, -1)
        order = np.argsort(keys); skeys = keys[order]
        def pin_of(cell, mp):
            k = cell * n_mp + mp
            i = np.searchsorted(skeys, k)
            i = np.minimum(i, len(skeys) - 1)
            return np.where(skeys[i] == k, order[i], -1)
        am = t['a_master'].astype(np.int64)
        cm_order = np.argsort(c_master, kind='stable')
        cnt = np.bincount(c_master[c_master >= 0], minlength=len(m_ptr) - 1)
        start = np.concatenate([[0], np.cumsum(cnt)])[:-1] + int((c_master < 0).sum())
        reps = cnt[am]
        lib_id = np.repeat(np.arange(len(am)), reps)
        within = np.arange(len(lib_id)) - np.repeat(np.cumsum(reps) - reps, reps)
        icell = cm_order[start[am[lib_id]] + within]
        fr = pin_of(icell, t['a_from'].astype(np.int64)[lib_id]); to = pin_of(icell, t['a_to'].astype(np.int64)[lib_id])
        keep = (fr >= 0) & (to >= 0)
        lib_id, fr, to = lib_id[keep], fr[keep], to[keep]
        atype = t['a_type'][lib_id].astype(np.int64); asense = t['a_sense'][lib_id].astype(np.int64)
        # constants from tie cells: arcs into a constant output, or from an input that cannot change it, are off for
        # the arrival search, and the search's sense narrows (OpenSTA's sim); delay calculation (graph slews) still
        # uses every arc with its Liberty sense (GraphDelayCalc's DcalcPred ignores constants)
        asense_lib = asense.copy()
        off, asense = self._constants(d, info, t, p_cell, p_mpin, pdir, p_net, n_ptr, c_master, fr, to, atype, lib_id,
                                      asense)
        self._arcs_all = (lib_id, fr, to, atype, asense_lib)            # every instance arc (attar.eval.timing.power)
        self._arc_cell = p_cell[fr]                                      # its instance (resized())

        # nets: one driver, its sinks
        drv, n_fr, n_to = self._net_arcs(pdir, p_net, len(n_ptr) - 1)
        self.net_driver = drv

        # clock network: from the clock source ports through nets and combinational arcs, up to register clock pins
        clocks = list(info['clocks'].items())
        self.clock_names = [k for k, _ in clocks]
        C = len(clocks)
        seq_clk = np.zeros(P, bool)
        seq_clk[fr[np.isin(atype, (T_RISE_EDGE, T_FALL_EDGE, T_SETUP_R, T_HOLD_R, T_SETUP_F, T_HOLD_F))]] = True
        clk_of = np.full(P, -1, np.int64); par = np.zeros(P, np.int64)
        comb = np.isin(atype, (T_COMB, T_TRISTATE))
        e_fr = np.concatenate([n_fr, fr[comb]]); e_to = np.concatenate([n_to, to[comb]])
        e_inv = np.concatenate([np.zeros(len(n_fr), np.int64), (asense[comb] == S_NEG).astype(np.int64)])
        eo = np.argsort(e_fr, kind='stable'); e_fr, e_to, e_inv = e_fr[eo], e_to[eo], e_inv[eo]
        e_ptr = np.searchsorted(e_fr, np.arange(P + 1))
        frontier = []
        for ci, (_, c) in enumerate(clocks):
            for cell in c['sources']:
                for p in np.nonzero(p_cell == cell)[0]:
                    if clk_of[p] < 0:
                        clk_of[p] = ci; frontier.append(p)
        frontier = np.asarray(frontier, np.int64)
        while len(frontier):
            f = frontier[~seq_clk[frontier]]
            if not len(f):
                break
            lo, hi = e_ptr[f], e_ptr[f + 1]
            rep = hi - lo
            src = np.repeat(f, rep)
            ei = np.repeat(lo - np.cumsum(rep) + rep, rep) + np.arange(rep.sum()) if rep.sum() else np.zeros(0, np.int64)
            nxt = e_to[ei]
            new = clk_of[nxt] < 0
            nxt, src, ei = nxt[new], src[new], ei[new]
            nxt, first = np.unique(nxt, return_index=True)
            clk_of[nxt] = clk_of[src[first]]; par[nxt] = par[src[first]] ^ e_inv[ei[first]]
            frontier = nxt
        clk_net = clk_of >= 0
        self.clk_of, self.par = clk_of, par
        # propagated clocks (set_propagated_clock): their network is timed (clock tree delays and slews); ideal clocks'
        # is not (an ideal latency and transition at the register clock pins)
        self.prop_clk = np.array([bool(c.get('propagated')) for _, c in clocks], bool)
        pclk = clk_net & (self.prop_clk[np.maximum(clk_of, 0)] if C else False)
        iclk = clk_net & ~pclk
        self.pclk, self.iclk = pclk, iclk

        # data graph: net and combinational arcs not into the clock network; launch arcs from clock pins. Delay
        # calculation also times the arcs the search does not use (constant-disabled arcs; register clock-to-output
        # arcs whose clock pin no clock reaches): they set slews only (c_arr False)
        # (OpenROAD's delay calculation skips arcs out of constant pins, as the search does: an output whose inputs are
        # all constant keeps slew 0; an arc from a live input into a constant output still sets its slew)
        # a propagated clock's network and launch arcs (clock pin -> output) are ordinary arcs of the search; an
        # ideal clock's network sets slews only (OpenSTA's graph slews there, with no wire parasitics: wires())
        nk = np.ones(len(n_to), bool)
        edge = np.isin(atype, (T_RISE_EDGE, T_FALL_EDGE))
        from_const = self.const_net[p_net[fr]] >= 0
        plaunch = edge & pclk[fr] & ~clk_net[to] & ~off
        ck = ((comb | (edge & (clk_of[fr] < 0))) | plaunch) & ~from_const
        # combinational loops: the edges OpenSTA's levelization disables (Levelize::findBackEdges) are not searched
        ldq = self._latch_d_to_q(d, t, lib_id, atype)
        loop_arc, loop_net = self._loop_edges(P, n_fr, n_to, fr, to, atype, ldq, p_cell, d.raw['p_mpin'])
        ck &= ~loop_arc
        self.loop_edges = (np.nonzero(loop_arc)[0], np.nonzero(loop_net)[0])
        launch = edge & iclk[fr] & ~clk_net[to] & ~off
        self.net_iclk = np.zeros(len(n_ptr) - 1, bool)
        self.net_iclk[drv >= 0] = iclk[drv[drv >= 0]]
        # (a data pin into a propagated clock network, e.g. a clock gate's enable: its arrivals are data, not the
        # clock's (OpenSTA's tags are not clock tags there), so they do not become clock arrivals; slews only)
        d2c = ~clk_net[fr] & pclk[to]
        # latch D -> Q arcs are not ordinary arcs of the search (Latches::latchOutArrival): a latch whose enable a clock
        # reaches passes data that arrives while it is open, as data of the enable's clock (_latch_prepare: the stage
        # reads a transformed copy of D's arrivals); one whose enable no clock reaches passes nothing (slews only)
        clocked = np.zeros(len(d.raw['c_master']) + 1, bool)
        clocked[p_cell[fr[edge & clk_net[fr]]]] = True
        chk = np.isin(atype, (T_SETUP_R, T_HOLD_R, T_SETUP_F, T_HOLD_F)) & (clk_of[fr] >= 0) & ~off
        # per instance arc: delay calculation (ck), the arrival search (arr: the rest set slews only), launch and check
        # arcs, the search's sense, latch D -> Q arcs (ldq) and the clocked ones (lq)
        self._arc_flags = {'ck': ck, 'arr': ((comb & ~iclk[fr] & ~iclk[to] & ~d2c & ~ldq) | plaunch) & ~off,
                           'launch': launch, 'chk': chk, 'asense': asense, 'ldq': ldq, 'lq': ldq & clocked[p_cell[fr]]}
        self._psrc = np.nonzero(pclk & np.isin(p_cell, [c_ for _, c in clocks for c_ in c['sources']]))[0]
        self._set_graph(n_fr[nk], n_to[nk], p_net, loop_net[nk])

        self._set_tables(t, tmin)
        self.sink_thr = T(sthr)

        # clocks and constraints
        self.clocks = [c for _, c in clocks]
        su, ho = _relationships(self.clocks) if C else (np.zeros((0, 0)), np.zeros((0, 0)))
        excl = np.zeros((C, C), bool)
        cidx = {k: i for i, k in enumerate(self.clock_names)}
        for g in info.get('clock_groups', []):
            gs = [[cidx[n] for n in grp if n in cidx] for grp in g['groups']]
            for i, ga in enumerate(gs):
                for j, gb in enumerate(gs):
                    if i != j:
                        for x in ga:
                            for y in gb:
                                excl[x, y] = True
        su_t = np.repeat(np.repeat(excl, 2, 0), 2, 1)
        su[su_t] = np.nan; ho[su_t] = np.nan
        self.rel_setup, self.rel_hold = T(su, torch.float32), T(ho, torch.float32)
        self.wf = T([c['waveform'] for c in self.clocks] or np.zeros((0, 2)), torch.float32)
        self.lat = T([c.get('latency', 0.0) for c in self.clocks] or np.zeros(0), torch.float32)
        # set_clock_transition: the ideal clock's slew at the register clock pins, rise / fall (default 0)
        self.ctr = T([c.get('transition', [0.0, 0.0]) for c in self.clocks] or np.zeros((0, 2)), torch.float32)
        self.unc_s = T([c.get('uncertainty_setup', c.get('uncertainty', 0.0)) for c in self.clocks] or np.zeros(0), torch.float32)
        self.unc_h = T([c.get('uncertainty_hold', c.get('uncertainty', 0.0)) for c in self.clocks] or np.zeros(0), torch.float32)
        io_mask = np.isin(p_cell, a['io_cell']) if 'io_cell' in a else np.zeros(len(p_cell), bool)
        port_pin = dict(zip(p_cell[io_mask].tolist(), np.nonzero(io_mask)[0].tolist()))
        self.in_delay = [(port_pin[e['cell']], cidx.get(e['clock'], -1), e) for e in info.get('input_delay', [])
                         if e['cell'] in port_pin and e['clock'] in cidx and not clk_net[port_pin[e['cell']]]]
        self.out_delay = [(port_pin[e['cell']], cidx.get(e['clock'], -1), e) for e in info.get('output_delay', [])
                          if e['cell'] in port_pin and e['clock'] in cidx]
        self.in_slew = {port_pin[int(c)]: v for c, v in info.get('input_transition', {}).items() if int(c) in port_pin}
        # min analysis (set_input_transition -min; one set without -max sets both, an unset slew is 0); an IR attached
        # before the min slews were kept has the max ones only
        self.in_slew_min = self.in_slew if 'input_transition_min' not in info else \
            {port_pin[int(c)]: v for c, v in info['input_transition_min'].items() if int(c) in port_pin}
        rc = info.get('rc') or {}
        self.r_sig, self.c_sig = (rc.get('signal') or [0.0, 0.0])
        self.cut_res = float(rc.get('cut_res', 0.0))
        # clock wire RC (set_wire_rc -clock) on the non-leaf clock nets, as OpenROAD's estimate_parasitics
        # (GlobalRouter::isNonLeafClock: a net of USE CLOCK none of whose pins is a register clock pin); the rest
        # signal RC
        self.r_clk, self.c_clk = (rc.get('clock') or [self.r_sig, self.c_sig])
        regclk = np.zeros(P, bool)
        regclk[fr[np.isin(atype, (T_RISE_EDGE, T_FALL_EDGE))]] = True
        self.net_clkrc = self._nonleaf_clock_nets(d, p_net, regclk)
        rv_sig = self._pin_vias(d, info, rc, p_cell, p_mpin, io_mask)
        if self.net_clkrc.any() and rc.get('clock_layers'):
            rv_clk = self._pin_vias(d, info, rc, p_cell, p_mpin, io_mask, layers=rc['clock_layers'])
            rv_sig = np.where(self.net_clkrc[p_net], rv_clk, rv_sig)
        self.pin_rvia = T(rv_sig, torch.float32)
        self.p_cell_np = p_cell
        self.pi = None
        self.pin_net = d.p_net
        drv_t = torch.as_tensor(drv, device=dev)
        self.drv_nets = torch.nonzero(drv_t >= 0).flatten(); self.drv_pins = drv_t[self.drv_nets]
        self._prepare_static()
        self._wire_setup()
        if parasitics == 'global_routing':
            self._gr_setup()
        self._graph = None
        self._ws = None                              # placement wires for the CUDA graph: (cw, elm, pi), static
        self.use_graph = self.dev.type == 'cuda'
        from . import dmp
        self.steps = dmp.EAGER
        self.triton = None
        self.host = None                        # on the CPU: the delay calculation in C++ (attar.eval.timing.dmp_host)
        if self.dev.type == 'cpu':
            from . import dmp_host
            if dmp_host.available():
                self.host = dmp_host
                self.host_tables = dmp_host.Tables(self.t_ix1, self.t_ix2, self.t_val, self.t_n)
        if self.dev.type == 'cuda':
            try:
                from . import dmp_triton
                self.triton = dmp_triton
                self.t_n32 = self.t_n.to(torch.int32).contiguous()
                self._prepare_triton()
            except Exception:  # noqa: BLE001  (no Triton: the PyTorch reference path)
                self.triton = None
            if self.triton is not None:
                _first_compile_notice()
        self._mp_names = None; self._sink_drv = None

    # -- propagation ----------------------------------------------------------------------------------------------------
    def run(self, pos=None, crpr=True):
        """Time the design at pos (default: the design's placement). Returns a TimingResult. On CUDA the whole
        computation is recorded once as a CUDA graph and replayed (positions copied into a static buffer).
        crpr: with propagated clocks, remove clock reconvergence pessimism from register checks (OpenSTA's default,
        attar.eval.timing.crpr; after the replay, eager); False: as OpenSTA's sta::set_crpr_enabled 0."""
        if self.__dict__.get('_heavy_stale'):              # after netlist edits followed by the CPU engine
            r = self._run_light(pos, crpr)
            if r is not None:
                return r
            self._materialize(run=False)                    # (then a full run, below)
        pos = self.d.pos if pos is None else pos
        self._last_pos = pos.detach().clone()          # the run's placement (TimingResult.parasitics / trees)
        self._sync_pins()
        if self.parasitics == 'global_routing':
            self._gr_update()
        if not self.use_graph:
            out = self._run_core(pos)
            self._loads(self._cw)                       # (driver loads: drv, power; not read by the timing)
            return self._result(*out, crpr=crpr)
        with torch.cuda.device(self.dev):
            if self.parasitics == 'placement':          # eager (only the nets that changed), into static buffers
                cw, elm = self.wires(pos)
                if self._ws is None:
                    self._ws = (cw.clone(), elm.clone(), self.pi.clone())
                else:
                    self._ws[0].copy_(cw); self._ws[1].copy_(elm); self._ws[2].copy_(self.pi)
                self.pi = self._ws[2]
                if self.__dict__.get('_timed') and self.incremental and not getattr(self, '_inc_full', False) \
                        and self._inc_choose():
                    self._inc_get()                    # (its one-time index is not part of a run's time)
                    t0 = time.perf_counter()
                    r = self._run_incremental(cw, elm, crpr)
                    if r is not None:                  # (TimingResult reads its summary from the device: synced)
                        self._inc_time('inc', time.perf_counter() - t0)
                        return r
            self._inc_full = False
            replay = self._graph is not None
            t0 = time.perf_counter()
            if self._graph is None:
                from ...kernels import deterministic_off
                self._pos_buf = pos.detach().clone()
                # the timer has no float atomics: it is reproducible without torch's deterministic flag, whose
                # sorting scatters cannot be captured (a timing callback inside a deterministic global placement)
                with deterministic_off():
                    st_ = torch.cuda.Stream(); st_.wait_stream(torch.cuda.current_stream())
                    with torch.cuda.stream(st_):            # warm-up before the capture (results dropped)
                        for _ in range(2):
                            self._run_core(self._pos_buf)
                    torch.cuda.current_stream().wait_stream(st_)
                    g = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(g):
                        self._g_out = self._run_core(self._pos_buf)
                self._graph = g
            self._pos_buf.copy_(pos)
            self._graph.replay()
            self._timed = True                          # (the incremental re-timing starts from here)
            self._state_ver = self.__dict__.get('_state_ver', 0) + 1    # (attar.eval.timing.inplace checks it)
            self._loads(self._cw)                       # eager (a fixed-order sum, not capturable)
            r = self._result(self._g_out[0].clone(), self._g_out[1].clone(), crpr=crpr)
            if replay:
                self._inc_time('full', time.perf_counter() - t0)
            return r

    incremental = True          # run(): after a full run, re-time only the cone of the nets whose parasitics changed
    INC_PROBE = 16              # with incremental re-timing slower than a full run on average: try it every so often

    def _run_light(self, pos, crpr):
        """A run while the levels and stages are dropped (attar.eval.timing.inplace.update_light): the wires of the
        changed nets, the CPU engine's re-timing of their cone, the checks. None where it cannot (no engine, too
        many nets changed, an input-port net changed, a cone over a fifth of the arcs): the caller rebuilds."""
        C = self.__dict__.get('_cpu')
        if C is None or not self.__dict__.get('_timed') or self.parasitics != 'placement' or \
                self.__dict__.get('_inc_full'):
            return None
        pos = self.d.pos if pos is None else pos
        self._last_pos = pos.detach().clone()
        self._sync_pins()
        cw, elm = self.wires(pos)
        dirty = self._wires_dirty
        if dirty is None:
            return None
        self._elm, self._cw = elm, cw
        self._loads(cw)
        dn = torch.nonzero(dirty).flatten()
        if len(dn):
            if bool(dirty[self._port_net].any()):
                return None
            drv = torch.as_tensor(self.net_driver, device=self.dev)[dn]
            drv = drv[drv >= 0]
            seeds = torch.cat([drv * 2, drv * 2 + 1])
            if not C.run(dirty, dn, seeds, self.pi, elm, max(C.MAX_ENTRIES, C.n_alive() // 5)):
                return None
        return self._result(*self._checks(), crpr=crpr)

    def _inc_time(self, kind, sec):
        """Running averages of the incremental and the full runs' times (which one run() picks; both give the same
        result bit for bit)."""
        t = getattr(self, '_inc_t', None)
        if t is None:
            t = self._inc_t = {'inc': None, 'full': None, 'skip': 0}
        t[kind] = sec if t[kind] is None else 0.7 * t[kind] + 0.3 * sec

    def _inc_choose(self):
        t = getattr(self, '_inc_t', None)
        if t is None or t['inc'] is None or t['full'] is None or t['inc'] < t['full']:
            return True
        t['skip'] += 1
        if t['skip'] >= self.INC_PROBE:
            t['skip'] = 0
            return True
        return False

    def _cpu_engine(self, inc):
        """The CPU sweep's engine (attar.eval.timing.cpu_inc.CpuEngine), made from the GPU index inc on its second
        re-timing (its host copies cost about a hundred GPU sweeps of a small cone: an index used once keeps the GPU
        sweep); None before, and where it cannot run (no compiler; a delay model in float32: only the float64
        kernels have a CPU twin)."""
        c = self.__dict__.get('_cpu')
        if c is not None or self.precision != 'double' or self.__dict__.get('_cpu_failed'):
            return c
        inc.runs = inc.__dict__.get('runs', 0) + 1
        if inc.runs < 2:
            return None
        from .cpu_inc import CpuEngine
        try:
            c = self._cpu = CpuEngine(inc)
        except OSError:                                 # (no compiler: the GPU sweep only)
            self._cpu_failed = True
        return c

    def _inc_get(self):
        inc = getattr(self, '_inc', None)
        if inc is None:
            from .incremental import Incremental
            inc = self._inc = Incremental(self)
        return inc

    def _run_incremental(self, cw, elm, crpr):
        """The cone-limited re-timing of attar.eval.timing.incremental (bit for bit a full run's), or None: a full run."""
        inc = self._inc_get()
        if not inc.ok:
            return None
        t = getattr(self, '_inc_t', None)
        budget = 2 * t['full'] if t is not None and t['full'] is not None else None
        if not inc.run(self._wires_dirty, cw, elm, budget):
            return None
        return self._result(*self._checks(), crpr=crpr)

    def _result(self, setup, hold, crpr=True):
        cr = None
        if crpr and bool(self.prop_clk.any()) and len(self.k_lib):
            if getattr(self, '_crpr', None) is None:
                from .crpr import Crpr
                self._crpr = Crpr(self)
            cr = self._crpr
            cr.uncovered = 0
            setup, hold = self._checks(crpr=cr.run())
        res = TimingResult(self, setup, hold)
        res.crpr = None if cr is None else {'entries': cr.entries, 'uncovered': cr.uncovered, 'clock_muxes': cr.n_multi}
        return res

    def _loads(self, cw):
        """The run's loads per driver pin (net wire cap + sink pin caps, max and min pin capacitances: self.load and
        self.load_min, read by TimingResult.arrivals; the delay calculation reads the pi models), summed when read:
        this keeps the run's wire capacitance (a sum over every net is a large part of a small incremental run)."""
        self.__dict__['_load_cw'] = (cw.clone() if cw is not None else None, )
        self.__dict__.pop('_load', None)

    def _loads_now(self):
        dev, P = self.dev, self.P
        cw, = self.__dict__.get('_load_cw', (None, ))
        seg = getattr(self, '_load_seg', None)
        if seg is None:
            from .drv import SegSum
            seg = self._load_seg = SegSum(self.n_net, len(self.d.n_ptr) - 1)
        net_load = seg(self.pin_cap[self.n_to])                  # summed in a fixed order (index_add_ is not)
        net_min = seg(self.pin_cap_min[self.n_to])
        if cw is not None:
            net_load += cw[:, None]; net_min += cw[:, None]
        load = torch.zeros(P, 2, device=dev); load[self.drv_pins] = net_load[self.drv_nets]
        load_min = torch.zeros(P, 2, device=dev); load_min[self.drv_pins] = net_min[self.drv_nets]
        self.__dict__['_load'] = (load, load_min)

    @property
    def load(self):
        if self.__dict__.get('_load') is None:
            self._loads_now()
        return self.__dict__['_load'][0]

    @property
    def load_min(self):
        if self.__dict__.get('_load') is None:
            self._loads_now()
        return self.__dict__['_load'][1]

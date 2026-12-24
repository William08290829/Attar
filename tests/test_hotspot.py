"""The hotspot repair post-pass (attar.algo.hotspot.repair, global_route(hotspot=True))."""
import json
import os
import time
import unittest

import numpy as np

from common import need

from attar.eval import route
from attar.algo import hotspot
from attar.eval.timing import grpar

GCD = 'after_fp/orfs_asap7/gcd'
ADJ = 0.8                    # a capacity reduction under which a short routing leaves overflow on gcd


def pieces(rt, n_ptr):
    """Per net, the connected pieces of its route with its pins (segment ends meet at equal (x, y, level))."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    s, sn = rt.seg, rt.seg_net
    p_net = np.repeat(np.arange(rt.E), np.diff(n_ptr))
    pm = rt.routed()[p_net] & (rt.pin_layer >= 1)
    k = np.concatenate([np.stack([sn, s[:, 0], s[:, 1], s[:, 2]], 1), np.stack([sn, s[:, 3], s[:, 4], s[:, 5]], 1),
                        np.stack([p_net[pm], rt.pin_grid[pm, 0], rt.pin_grid[pm, 1], rt.pin_layer[pm]], 1)])
    _, inv = np.unique(k, axis=0, return_inverse=True)
    inv = inv.ravel()
    S = len(s)
    m = int(inv.max()) + 1
    A = coo_matrix((np.ones(S), (inv[:S], inv[S:2 * S])), shape=(m, m))
    _, lab = connected_components(A, directed=False)
    node_net = np.zeros(m, np.int64); node_net[inv] = k[:, 0]
    pairs = np.unique(np.stack([node_net, lab], 1), axis=0)
    return np.bincount(pairs[:, 0], minlength=rt.E)


def _die(_):
    """A region job whose worker process dies (as one does that cannot import the caller's script)."""
    os._exit(3)


class HotspotTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.d = need(GCD)
        cls.d.load_reference()
        cls.rt, cls.st = route.global_route(cls.d, engine='pattern', verbose=False, adjustment=ADJ, iterations=2,
                                            la_iterations=2)
        cls.rt2, cls.hs = hotspot.repair(cls.d, cls.rt, adjustment=ADJ, verbose=False)

    def test_overflow(self):
        hs = self.hs
        self.assertEqual(hs['overflow_3d_before'], self.st['overflow_3d'])     # the routers' count of the routes
        self.assertGreater(hs['overflow_3d_before'], 0)
        self.assertLess(hs['overflow_3d'], hs['overflow_3d_before'])
        self.assertGreater(hs['nets_changed'], 0)
        self.assertTrue(hs['rounds'])
        # the stats are those of the routes returned
        g, h3, v3 = __import__('attar.eval.rules.routing', fromlist=['capacity']).capacity(self.d, adjustment=ADJ)
        U = hotspot._to_units(self.rt2, g)
        L = g['layers'][1] + 1
        dh, dv = hotspot._demand(U, L, g['nx'], g['ny'])
        self.assertEqual(hotspot._overflow(dh, dv, h3[:L], v3[:L])[0], hs['overflow_3d'])
        self.assertEqual(hs['vias'], self.rt2.vias())
        self.assertEqual(hs['wirelength_um'], self.rt2.wirelength(g['tile']))

    def test_routes(self):
        d, rt, rt2 = self.d, self.rt, self.rt2
        n_ptr = d.raw['n_ptr']
        self.assertTrue(np.array_equal(rt.routed(), rt2.routed()))
        c0, c1 = pieces(rt, n_ptr), pieces(rt2, n_ptr)
        r = rt.routed()
        self.assertTrue((c1[r] <= c0[r]).all())                         # no net falls apart
        self.assertTrue((c1[r] == 1).all())
        with open(os.path.join(d.path, 'timing.json')) as f:
            rc = json.load(f)['rc']
        net = grpar.build(d, rt2, rc)
        self.assertEqual(net['pins_missing'], 0)
        s = rt2.seg
        planar = s[:, 2] == s[:, 5]
        self.assertTrue(((s[planar, 0] == s[planar, 3]) | (s[planar, 1] == s[planar, 4])).all())
        self.assertTrue(((s[~planar, 0] == s[~planar, 3]) & (s[~planar, 1] == s[~planar, 4])).all())
        self.assertTrue((np.diff(rt2.seg_net) >= 0).all())
        # the nets it did not change keep their segments, in their order
        changed = np.zeros(rt.E, bool)
        a = {n: rt.seg[rt.seg_net == n] for n in np.unique(rt.seg_net)}
        b = {n: rt2.seg[rt2.seg_net == n] for n in np.unique(rt2.seg_net)}
        for n in a:
            changed[n] = not np.array_equal(a[n], b[n])
        self.assertGreater(int(changed.sum()), 0)
        self.assertLessEqual(int(changed.sum()), self.hs['nets_changed'])     # (a net may be rebuilt as it was)

    def test_no_overflow(self):
        """Routes without overflow: the same object back."""
        rt, st = route.global_route(self.d, engine='pattern', verbose=False)
        self.assertEqual(st['overflow_3d'], 0)
        rt2, hs = hotspot.repair(self.d, rt, verbose=False)
        self.assertIs(rt2, rt)
        self.assertEqual(hs['overflow_3d'], 0)
        self.assertEqual(hs['nets_changed'], 0)

    def test_workers(self):
        """The result does not depend on the number of worker processes."""
        rt3, hs3 = hotspot.repair(self.d, self.rt, adjustment=ADJ, verbose=False, workers=1)
        self.assertTrue(np.array_equal(rt3.seg, self.rt2.seg) and np.array_equal(rt3.seg_net, self.rt2.seg_net))
        self.assertEqual(hs3['overflow_3d'], self.hs['overflow_3d'])

    def test_column_generation(self):
        """cg_rounds=5: never more overflow, connected routes; each round reports its regions' most column generation
        rounds (1 to 5; 0 without it)."""
        rt3, hs3 = hotspot.repair(self.d, self.rt, adjustment=ADJ, verbose=False, cg_rounds=5)
        self.assertLessEqual(hs3['overflow_3d'], self.hs['overflow_3d_before'])
        self.assertTrue((pieces(rt3, self.d.raw['n_ptr'])[rt3.routed()] == 1).all())
        self.assertTrue(all(1 <= r['cg_rounds_max'] <= 5 for r in hs3['rounds']))
        n = self.hs['cg_rounds']                                   # (the default's choice: 10 on gcd, 0 on large repairs)
        self.assertTrue(all(1 <= r['cg_rounds_max'] <= n if n else r['cg_rounds_max'] == 0 for r in self.hs['rounds']))

    def test_cg_pieces(self):
        """cg_rounds='auto' with work_limit: column generation (10 rounds) when the first round has fewer than
        cg_pieces pieces, none otherwise; the same routes as those cg_rounds given explicitly."""
        kw = dict(adjustment=ADJ, verbose=False, timing=None)
        rt_on, hs_on = hotspot.repair(self.d, self.rt, cg_pieces=10 ** 9, **kw)
        rt_off, hs_off = hotspot.repair(self.d, self.rt, cg_pieces=0, **kw)
        self.assertEqual((hs_on['cg_rounds'], hs_off['cg_rounds']), (10, 0))
        self.assertEqual(hs_on['pieces_first'], hs_on['rounds'][0]['pieces'])     # (counted in full below the bound)
        self.assertEqual(hs_off['pieces_first'], 0)                               # (the count stops at cg_pieces)
        _, hs_mid = hotspot.repair(self.d, self.rt, cg_pieces=5, rounds=1, **kw)
        self.assertEqual(hs_mid['cg_rounds'], 0)
        self.assertTrue(5 <= hs_mid['pieces_first'] < hs_on['pieces_first'])      # (stopped once it reached 5)
        rt10, _ = hotspot.repair(self.d, self.rt, cg_rounds=10, **kw)
        rt0, _ = hotspot.repair(self.d, self.rt, cg_rounds=0, **kw)
        self.assertTrue(np.array_equal(rt_on.seg, rt10.seg) and np.array_equal(rt_on.seg_net, rt10.seg_net))
        self.assertTrue(np.array_equal(rt_off.seg, rt0.seg) and np.array_equal(rt_off.seg_net, rt0.seg_net))

    def test_cg_pieces_boundary(self):
        """cg_pieces is a strict bound: the first round's own piece count turns column generation off, one more on."""
        kw = dict(adjustment=ADJ, verbose=False, timing=None, rounds=1)
        _, hs = hotspot.repair(self.d, self.rt, cg_pieces=10 ** 9, **kw)       # (counted in full)
        n = hs['pieces_first']
        self.assertGreater(n, 0)
        self.assertEqual(hotspot.repair(self.d, self.rt, cg_pieces=n, **kw)[1]['cg_rounds'], 0)
        self.assertEqual(hotspot.repair(self.d, self.rt, cg_pieces=n + 1, **kw)[1]['cg_rounds'], 10)

    def test_cg_keys(self):
        """cg_rounds / pieces_first are always in the stats: without overflow (nothing counted: 0, None; no column
        generation is reported that did not run, in either mode) and with work_limit=None ('auto': 10, not counted)."""
        rt, st = route.global_route(self.d, engine='pattern', verbose=False)
        self.assertEqual(st['overflow_3d'], 0)
        for kw in ({}, {'cg_pieces': 0}, {'work_limit': None}, {'cg_rounds': 10}):
            _, hs = hotspot.repair(self.d, rt, verbose=False, **kw)
            self.assertEqual((hs['cg_rounds'], hs['pieces_first']), (0, None))
        _, hs = hotspot.repair(self.d, self.rt, adjustment=ADJ, verbose=False, timing=None, work_limit=None,
                               rounds=1)
        self.assertEqual((hs['cg_rounds'], hs['pieces_first']), (10, None))

    def test_cg_knobs_checked(self):
        """cg_rounds ('auto' or an int >= 0), cg_pieces (an int >= 0) and cg_tol (a number >= 0) are checked."""
        for k, v in (('cg_rounds', 'Auto'), ('cg_rounds', -1), ('cg_rounds', 2.5), ('cg_rounds', None),
                     ('cg_pieces', -1), ('cg_pieces', None), ('cg_pieces', 4000.0), ('cg_pieces', True),
                     ('cg_tol', None), ('cg_tol', -0.1), ('cg_tol', float('nan')), ('cg_tol', '0.02')):
            with self.assertRaises(ValueError, msg='%s=%r' % (k, v)):
                hotspot.repair(self.d, self.rt, adjustment=ADJ, verbose=False, timing=None, **{k: v})

    def _cg_per_region(self, **kw):
        """repair in this process; per region solved, its column generation rounds."""
        from unittest import mock
        out = []
        real = hotspot._solve_region

        def solve(job):
            r = real(job)
            out.append(r[2].get('cg_rounds', 0))
            return r
        with mock.patch.object(hotspot, '_map', lambda pool, fn, jobs: [solve(j) for j in jobs]):
            hotspot.repair(self.d, self.rt, adjustment=ADJ, verbose=False, timing=None, rounds=1, **kw)
        return out

    def test_cg_tol_stops_early(self):
        """cg_tol with work_limit: fewer column generation rounds at 0.5 than at 0 (to its end); with work_limit=None
        it would have no effect, so passing it raises."""
        a = self._cg_per_region(cg_rounds=10, cg_tol=0.0)
        b = self._cg_per_region(cg_rounds=10, cg_tol=0.5)
        self.assertEqual(len(a), len(b))
        self.assertLess(sum(b), sum(a))
        self.assertTrue(all(x <= y for x, y in zip(b, a)))
        with self.assertRaises(ValueError):
            self._cg_per_region(cg_rounds=10, cg_tol=0.5, work_limit=None, time_limit=60.0)

    def test_cg_knobs_not_ignored(self):
        """A knob that would be ignored raises: cg_tol with work_limit=None or cg_rounds=0, cg_pieces unless
        cg_rounds='auto' with work_limit. cg_tol with an explicit cg_rounds and work_limit is used, and accepted."""
        kw = dict(adjustment=ADJ, verbose=False, timing=None)
        for bad in (dict(work_limit=None, cg_tol=0.3), dict(work_limit=None, cg_tol=0.02),
                    dict(work_limit=None, cg_pieces=5), dict(cg_rounds=10, cg_pieces=5),
                    dict(cg_rounds=0, cg_pieces=4000), dict(cg_rounds=0, cg_tol=0.02), dict(cg_rounds=0, cg_tol=0)):
            with self.assertRaises(ValueError, msg=repr(bad)):
                hotspot.repair(self.d, self.rt, **kw, **bad)
        _, hs = hotspot.repair(self.d, self.rt, cg_rounds=10, cg_tol=0.5, rounds=1, **kw)
        self.assertEqual((hs['cg_rounds'], hs['pieces_first']), (10, None))

    def test_timing_retry_keeps_cg(self):
        """Under the timing guard, a later try keeps the first try's cg_rounds (an int) and pieces_first."""
        from unittest import mock
        if 'wns_before' not in self.hs:
            self.skipTest('no static timing on this design')
        calls = []

        def fake(d, routes, *a, **k):
            calls.append(k.get('cg_rounds', 'auto'))
            st = {'overflow_3d': 1.0, 'overflow_3d_before': 1.0, 'overflow_2d': 1.0, 'overflow_2d_before': 1.0,
                  'vias': 0, 'vias_before': 0, 'wirelength_um': 0.0, 'wirelength_um_before': 0.0,
                  'nets_changed': 0, 'rounds': [], 'seconds': 0.0,
                  'cg_rounds': 10 if len(calls) == 1 else k['cg_rounds'], 'pieces_first': 7 if len(calls) == 1 else None}
            return routes, st
        with mock.patch.object(hotspot, '_repair', fake):
            _, hs = hotspot.repair(self.d, self.rt, adjustment=ADJ, verbose=False, timing_tol=-1e9,
                                   timing_steps=(0.05, 0.005))
        self.assertEqual(calls, ['auto', 10, 10])                  # (three tries: the first's choice kept)
        self.assertEqual((hs['cg_rounds'], hs['pieces_first']), (10, 7))

    def test_cg_tol(self):
        """cg_tol: column generation stops early (deterministically: the same routes on 1 and 2 workers), still never
        more overflow and connected routes."""
        kw = dict(adjustment=ADJ, verbose=False, timing=None, cg_pieces=10 ** 9, cg_tol=0.5, rounds=2)
        rt1, hs1 = hotspot.repair(self.d, self.rt, workers=1, **kw)
        rt2, _ = hotspot.repair(self.d, self.rt, workers=2, **kw)
        self.assertTrue(np.array_equal(rt1.seg, rt2.seg) and np.array_equal(rt1.seg_net, rt2.seg_net))
        self.assertLessEqual(hs1['overflow_3d'], hs1['overflow_3d_before'])
        self.assertTrue((pieces(rt1, self.d.raw['n_ptr'])[rt1.routed()] == 1).all())

    def test_region_time(self):
        """region_time=5 on the mocked clock (0.05 s per reading; no real-clock budget): a valid repair, never more
        overflow, its stats those of its routes."""
        hs, _, _ = self._fake_clock(0.05, region_time=5.0)
        self.assertLessEqual(hs['overflow_3d'], hs['overflow_3d_before'])
        self.assertEqual(hs['vias'], self._fake_rt.vias())

    def test_region_time_none(self):
        """region_time=None in the wall-clock mode: no per-region budget; still less overflow, connected routes."""
        rt, hs = hotspot.repair(self.d, self.rt, adjustment=ADJ, verbose=False, region_time=None, timing=None,
                                work_limit=None)
        self.assertLess(hs['overflow_3d'], hs['overflow_3d_before'])
        self.assertEqual(hs['vias'], rt.vias())
        self.assertTrue((pieces(rt, self.d.raw['n_ptr'])[rt.routed()] == 1).all())

    def test_work_limit(self):
        """work_limit=N: two runs (different worker counts) give the same routes; work_budget bounds the rounds."""
        kw = dict(adjustment=ADJ, verbose=False, timing=None, work_limit=20)
        rt1, hs1 = hotspot.repair(self.d, self.rt, workers=1, **kw)
        rt2, hs2 = hotspot.repair(self.d, self.rt, workers=2, **kw)
        self.assertLess(hs1['overflow_3d'], hs1['overflow_3d_before'])
        self.assertTrue(np.array_equal(rt1.seg, rt2.seg) and np.array_equal(rt1.seg_net, rt2.seg_net))
        rt3, hs3 = hotspot.repair(self.d, self.rt, work_budget=1, **kw)
        self.assertEqual(len(hs3['rounds']), 1)

    def test_wl_cap(self):
        """wl_cap=0: no re-solved piece longer than it was; still less overflow."""
        rt3, hs3 = hotspot.repair(self.d, self.rt, adjustment=ADJ, verbose=False, wl_cap=0, timing=None)
        self.assertLess(hs3['overflow_3d'], hs3['overflow_3d_before'])
        # (um: the pieces' gcell wire does not grow; segment ends at pins can add a little)
        self.assertLessEqual(hs3['wirelength_um'], hs3['wirelength_um_before'] * 1.01)
        self.assertTrue((pieces(rt3, self.d.raw['n_ptr'])[rt3.routed()] == 1).all())

    def test_timing(self):
        """timing='auto' on a design with timing: the critical nets frozen, WNS / TNS within the tolerance; timing=None
        is the timing-blind repair; a per-net weight array freezing every net changes nothing."""
        hs = self.hs
        if 'wns_before' not in hs:
            self.skipTest('no static timing on this design')
        self.assertGreaterEqual(hs['wns'], hs['wns_before'] - 1.0)
        self.assertGreaterEqual(hs['tns'], hs['tns_before'] - 1.0 - 0.01 * abs(hs['tns_before']))
        self.assertTrue(hs['timing_tries'])
        tm = self.d.timing(routes=self.rt2)
        self.assertAlmostEqual(float(tm.wns), hs['wns'], places=3)
        rb, hb = hotspot.repair(self.d, self.rt, adjustment=ADJ, verbose=False, timing=None)
        self.assertNotIn('wns_before', hb)
        self.assertLessEqual(hb['overflow_3d'], hs['overflow_3d'])
        rt3, hs3 = hotspot.repair(self.d, self.rt, adjustment=ADJ, verbose=False, timing=np.ones(self.rt.E))
        self.assertIs(rt3, self.rt)
        self.assertEqual(hs3['timing_frozen_nets'], self.rt.E)

    def test_timing_scalar(self):
        """timing=1 / np.bool_ are flags as True / False (not per-net weights, which raised IndexError); weights of the
        wrong shape are refused."""
        for t, ref in ((1, self.hs), (np.bool_(True), self.hs), (0, None), (np.bool_(False), None)):
            rt3, hs3 = hotspot.repair(self.d, self.rt, adjustment=ADJ, verbose=False, timing=t)
            if ref is None:
                self.assertNotIn('timing_frozen_nets', hs3)
            else:
                self.assertTrue(np.array_equal(rt3.seg, self.rt2.seg))
        with self.assertRaises(ValueError):
            hotspot.repair(self.d, self.rt, adjustment=ADJ, verbose=False, timing=np.ones(3))

    def _fake_clock(self, step, **kw):
        """repair in this process (the regions' jobs not in workers) under a clock that advances step seconds per
        reading: the region_time decisions become deterministic. Returns (stats, the time limits given to the column
        generation's LPs, per region solve the time limits given to its integer programs); the routes in
        self._fake_rt."""
        from unittest import mock

        class Clock:
            t = 0.0

            def time(self):
                Clock.t += step
                return Clock.t
        lps, ips = [], []
        real_lp = hotspot._lp
        import scipy.optimize
        real_milp = scipy.optimize.milp

        def lp(*a):
            lps.append(a[5])
            return real_lp(*a)

        def milp(*a, **k):
            ips.append(k['options'].get('time_limit'))
            return real_milp(*a, **k)
        with mock.patch.object(hotspot, 'time', Clock()), mock.patch.object(hotspot, '_lp', lp), \
                mock.patch.object(scipy.optimize, 'milp', milp), \
                mock.patch.object(hotspot, '_map', lambda pool, fn, jobs: [fn(j) for j in jobs]):
            self._fake_rt, hs = hotspot.repair(self.d, self.rt, adjustment=ADJ, verbose=False, timing=None, work_limit=None,
                                   rounds=1, cg_rounds=3, **kw)
        return hs, lps, ips

    def test_region_time_needs_wall_clock(self):
        """region_time with work_limit (the default 50 or given) is refused, not ignored."""
        for kw in ({}, {'work_limit': 10}):
            with self.assertRaises(ValueError):
                hotspot.repair(self.d, self.rt, adjustment=ADJ, verbose=False, timing=None, region_time=5, **kw)

    def test_region_time_bound(self):
        """region_time on a clock that advances one second per reading (deterministic): no region over the budget
        (up to a few readings); the column generation's LPs get at most what is left of its half."""
        for T in (100, 30):                                  # (30: the column generation's pricing cut short)
            hs, lps, ips = self._fake_clock(1.0, region_time=T, time_limit=20)
            self.assertLessEqual(hs['rounds'][0]['region_seconds_max'], T + 3)
            self.assertTrue(lps)
            self.assertTrue(all(x <= min(20, 0.6 * T) / 2 for x in lps))   # (half of what the negotiation left)
            # the two integer programs share what the column generation left: each at most half of it (HiGHS's
            # 0.5 s floor aside), never the whole remaining budget each
            self.assertTrue(ips)
            self.assertTrue(all(x <= max(min(20, 0.6 * T) / 2, 0.5) for x in ips))

    def test_region_time_spent(self):
        """A clock past the budget at every reading: the negotiation stops at its first net, the column generation
        at once (no LP), and the region keeps a valid result (no more overflow)."""
        hs, lps, _ = self._fake_clock(1000.0, region_time=10, time_limit=20)
        self.assertEqual(lps, [])
        self.assertLessEqual(hs['overflow_3d'], hs['overflow_3d_before'])

    def test_wl_cap_positive(self):
        """wl_cap a positive number: that cap in every round; less overflow, nets in one piece."""
        rt3, hs3 = hotspot.repair(self.d, self.rt, adjustment=ADJ, verbose=False, wl_cap=3, timing=None)
        self.assertTrue(all(r['wl_cap'] == 3 for r in hs3['rounds']))
        self.assertLess(hs3['overflow_3d'], hs3['overflow_3d_before'])
        self.assertTrue((pieces(rt3, self.d.raw['n_ptr'])[rt3.routed()] == 1).all())

    def test_auto_cap_then_uncapped(self):
        """wl_cap='auto' with work_limit: capped (0) from the first round when it re-solves cap_nets pairs or more;
        uncapped again once a capped round gains less than cap_gain of the overflow."""
        rt3, hs3 = hotspot.repair(self.d, self.rt, adjustment=ADJ, verbose=False, timing=None, cap_nets=1,
                                  cap_gain=1.0)
        r = hs3['rounds']
        self.assertGreaterEqual(len(r), 2)
        self.assertEqual(r[0]['wl_cap'], 0)
        self.assertIsNone(r[1]['wl_cap'])
        self.assertLessEqual(hs3['overflow_3d'], hs3['overflow_3d_before'])

    def test_wall_clock_mode(self):
        """work_limit=None (wall clock): a tiny time_budget ends the rounds after the first (and the auto cap's
        switch, 20 rounds at its pace over the budget, is taken); with cg_rounds the column generation runs under
        time_limit and gives the regions' LP bound."""
        rt3, hs3 = hotspot.repair(self.d, self.rt, adjustment=ADJ, verbose=False, timing=None, work_limit=None,
                                  time_budget=1e-6, time_limit=5.0)
        self.assertEqual(len(hs3['rounds']), 1)
        self.assertIsNone(hs3['rounds'][0]['wl_cap'])
        self.assertLessEqual(hs3['overflow_3d'], hs3['overflow_3d_before'])
        rt4, hs4 = hotspot.repair(self.d, self.rt, adjustment=ADJ, verbose=False, timing=None, work_limit=None,
                                  cg_rounds=3, time_limit=5.0, rounds=2)
        lb = hs4['rounds'][0]['lp_bound']                     # (the LPs' overflow: a lower bound, 0 allowed)
        self.assertTrue(0 <= lb <= hs4['overflow_3d_before'])
        self.assertLess(hs4['overflow_3d'], hs4['overflow_3d_before'])
        self.assertTrue((pieces(rt4, self.d.raw['n_ptr'])[rt4.routed()] == 1).all())

    def test_dead_worker(self):
        """A worker process that dies: a RuntimeError naming the __main__ guard, not a hang."""
        pool = hotspot._pool(1)
        try:
            with self.assertRaisesRegex(RuntimeError, '__name__'):
                hotspot._map(pool, _die, [0])
        finally:
            pool.shutdown(wait=True)

    def test_timing_guard_fallback(self):
        """Every try worse than timing_tol (forced: -1e9): each of timing_steps is tried, then the routes come back
        as they were (the same object, the stats those before)."""
        if 'wns_before' not in self.hs:
            self.skipTest('no static timing on this design')
        rt3, hs3 = hotspot.repair(self.d, self.rt, adjustment=ADJ, verbose=False, timing_tol=-1e9,
                                  timing_steps=(0.05,))
        self.assertIs(rt3, self.rt)
        self.assertEqual([t['freeze_w'] for t in hs3['timing_tries']], [0.5, 0.05])
        self.assertGreaterEqual(hs3['timing_tries'][1]['frozen'], hs3['timing_tries'][0]['frozen'])
        self.assertEqual(hs3['overflow_3d'], hs3['overflow_3d_before'])
        self.assertEqual(hs3['vias'], hs3['vias_before'])
        self.assertEqual(hs3['nets_changed'], 0)
        self.assertEqual((hs3['wns'], hs3['tns']), (hs3['wns_before'], hs3['tns_before']))
        self.assertIsNone(hs3['timing_freeze_w'])

    def test_units_built_once(self):
        """The routes' units and demand are built once per repair() call: the timing guard's tries (three here,
        forced by timing_tol=-1e9) share them, and each try reports the same overflow before."""
        from unittest import mock
        if 'wns_before' not in self.hs:
            self.skipTest('no static timing on this design')
        real, n = hotspot._to_units, []

        def count(*a, **k):
            n.append(1)
            return real(*a, **k)
        with mock.patch.object(hotspot, '_to_units', count):
            _, hs = hotspot.repair(self.d, self.rt, adjustment=ADJ, verbose=False, timing_tol=-1e9,
                                   timing_steps=(0.05, 0.005), rounds=1)
        self.assertEqual(len(hs['timing_tries']), 3)
        self.assertEqual(len(n), 1)
        self.assertEqual(hs['overflow_3d_before'], self.hs['overflow_3d_before'])

    def _fake_repair(self, sleep=0.0, out=None):
        """A _repair stand-in that returns out (default: the routes as they were) after sleep seconds, and the
        routes d.timing was called with."""
        from unittest import mock
        calls = []

        def fake(d, routes, *a, **k):
            time.sleep(sleep)
            return routes if out is None else out, {'overflow_3d': 1.0, 'overflow_3d_before': 1.0, 'overflow_2d': 1.0, 'overflow_2d_before': 1.0,
                            'vias': 0, 'vias_before': 0, 'wirelength_um': 0.0, 'wirelength_um_before': 0.0,
                            'nets_changed': 0, 'rounds': [], 'seconds': 0.0, 'cg_rounds': 0, 'pieces_first': None}
        real = self.d.timing

        def timing(*a, **k):
            calls.append(k.get('routes'))
            return real(*a, **k)
        return mock.patch.object(hotspot, '_repair', fake), mock.patch.object(self.d, 'timing', timing), calls

    def test_seconds_all_tries(self):
        """With the timing guard, stats['seconds'] is the whole call: all the tries (three, forced) and the timing."""
        if 'wns_before' not in self.hs:
            self.skipTest('no static timing on this design')
        p1, p2, _ = self._fake_repair(sleep=0.1)
        with p1, p2:
            _, hs = hotspot.repair(self.d, self.rt, adjustment=ADJ, verbose=False, timing_tol=-1e9,
                                   timing_steps=(0.05, 0.005))
        self.assertEqual(len(hs['timing_tries']), 3)
        self.assertGreaterEqual(hs['seconds'], 0.3)

    def test_no_extra_timing(self):
        """Tries that return the routes as they were are not timed again: one timing run in all (the routes before),
        whether the first try is kept or every try falls back."""
        if 'wns_before' not in self.hs:
            self.skipTest('no static timing on this design')
        for tol in (1.0, -1e9):
            p1, p2, calls = self._fake_repair()
            with p1, p2:
                hotspot.repair(self.d, self.rt, adjustment=ADJ, verbose=False, timing_tol=tol)
            self.assertEqual(len(calls), 1, tol)

    def test_timing_back_to_before(self):
        """Every try changes the routes and is worse in timing (forced): each try is timed, then the routes before
        are timed again (the timer holds them, as returned), and seconds covers it all."""
        if 'wns_before' not in self.hs:
            self.skipTest('no static timing on this design')
        p1, p2, calls = self._fake_repair(out=self.rt2)
        with p1, p2:
            rt, hs = hotspot.repair(self.d, self.rt, adjustment=ADJ, verbose=False, timing_tol=-1e9,
                                    timing_steps=(0.05,))
        self.assertIs(rt, self.rt)
        self.assertEqual([c is self.rt for c in calls], [True, False, False, True])
        self.assertGreater(hs['seconds'], 0.0)

    def test_budget_ends_tries(self):
        """time_budget is one budget for the timing guard's tries: once a try has spent it (the stand-in sleeps
        past it), no further try starts (each would run a round), and the routes come back as they were (the try
        made timing worse, forced)."""
        if 'wns_before' not in self.hs:
            self.skipTest('no static timing on this design')
        p1, p2, _ = self._fake_repair(sleep=0.2, out=self.rt2)
        with p1, p2:
            rt, hs = hotspot.repair(self.d, self.rt, adjustment=ADJ, verbose=False, timing_tol=-1e9,
                                    timing_steps=(0.05, 0.005), work_limit=None, time_budget=0.1)
        self.assertEqual(len(hs['timing_tries']), 1)
        self.assertIs(rt, self.rt)
        self.assertEqual(hs['nets_changed'], 0)

    def test_work_budget_across_tries(self):
        """work_budget is one budget for the timing guard's tries: each try gets what the tries before left (each
        stand-in try re-solves 120 pieces), and none starts once it is spent."""
        from unittest import mock
        if 'wns_before' not in self.hs:
            self.skipTest('no static timing on this design')
        for wb, want in ((300, [300, 180, 60]), (200, [200, 80]), (None, [None, None, None])):
            got = []

            def fake(d, routes, *a, **k):
                got.append(k.get('work_budget'))
                return routes, {'overflow_3d': 1.0, 'overflow_3d_before': 1.0, 'overflow_2d': 1.0,
                                'overflow_2d_before': 1.0, 'vias': 0, 'vias_before': 0, 'wirelength_um': 0.0,
                                'wirelength_um_before': 0.0, 'nets_changed': 0, 'rounds': [{'pieces': 120}],
                                'seconds': 0.0, 'cg_rounds': 0, 'pieces_first': None}
            with mock.patch.object(hotspot, '_repair', fake):
                hotspot.repair(self.d, self.rt, adjustment=ADJ, verbose=False, timing_tol=-1e9,
                               timing_steps=(0.05, 0.005), work_budget=wb)
            self.assertEqual(got, want, wb)

    def test_scipy_version(self):
        """An older scipy than 1.10 raises ImportError (milp takes node_limit from 1.9.3, mip_rel_gap from 1.10)."""
        from unittest import mock
        import scipy
        with mock.patch.object(scipy, '__version__', '1.9.3'):
            with self.assertRaisesRegex(ImportError, '1.10'):
                hotspot.repair(self.d, self.rt, adjustment=ADJ, verbose=False, timing=None)

    def test_knobs_checked(self):
        """A knob that would be ignored or misread raises: time_budget with work_limit (the default 50 or given),
        a cg_rounds / wl_cap / work_budget string other than 'auto'. time_budget with work_limit=None is taken."""
        kw = dict(adjustment=ADJ, verbose=False, timing=None)
        for bad in (dict(time_budget=60.0), dict(time_budget=60.0, work_limit=20), dict(cg_rounds='none'),
                    dict(wl_cap='none'), dict(wl_cap='Auto'), dict(work_budget='bogus'), dict(work_budget='Auto')):
            with self.assertRaises(ValueError, msg=repr(bad)):
                hotspot.repair(self.d, self.rt, **kw, **bad)
        _, hs = hotspot.repair(self.d, self.rt, work_limit=None, time_budget=600.0, rounds=1, **kw)
        self.assertLessEqual(hs['overflow_3d'], hs['overflow_3d_before'])

    def test_timing_string(self):
        """A timing string other than 'auto' is refused (not taken as 'auto')."""
        for t in ('yes', 'Auto'):
            with self.assertRaises(ValueError):
                hotspot.repair(self.d, self.rt, adjustment=ADJ, verbose=False, timing=t)

    def test_timing_missing(self):
        """Without the 'sta' fact: timing=True raises MissingFacts, timing='auto' repairs timing-blind."""
        from attar.facts import MissingFacts

        def require(*a, **k):
            raise MissingFacts('gcd', 'sta', ['liberty'])
        self.d.require = require
        try:
            with self.assertRaises(MissingFacts):
                hotspot.repair(self.d, self.rt, adjustment=ADJ, verbose=False, timing=True)
            rt3, hs3 = hotspot.repair(self.d, self.rt, adjustment=ADJ, verbose=False)
        finally:
            del self.d.require
        self.assertNotIn('wns_before', hs3)
        self.assertLess(hs3['overflow_3d'], hs3['overflow_3d_before'])


class NeverWorseTest(unittest.TestCase):
    """A region never comes back worse than its present routes: overflow first, then via_weight x vias + wire.
    One piece on a 2 x 2 gcell, one layer region, joining (0, 0) and (1, 0): its present route the edge between them
    (cost 2), the other candidate around the square (cost 6); no edge can overflow."""
    W, H, L = 2, 2, 1
    present = np.array([0])                          # (local edge ids: 0 / 1 horizontal at y 0 / 1, 2 / 3 vertical)
    around = np.array([1, 2, 3])

    def _cands(self):
        return [{self.present.tobytes(): self.present, self.around.tobytes(): self.around}]

    def test_program_keeps_present(self):
        """The stage-1 answer at the present routes' overflow but costlier, and no stage-2 answer (its node limit):
        the present routes, not the stage-1 answer."""
        from unittest import mock
        import scipy.optimize
        W, H, L = self.W, self.H, self.L

        def milp(c, **k):
            K = k['integrality'].astype(bool).sum()
            if np.any(c[:K]):                        # (stage 2: no solution within its node limit)
                return mock.Mock(x=None)
            x = np.zeros(len(c)); x[1] = 1           # (stage 1: overflow 0, the costlier candidate)
            return mock.Mock(x=x)
        big = np.full((L, H, W - 1), 9.0), np.full((L, H - 1, W), 9.0)
        with mock.patch.object(scipy.optimize, 'milp', milp):
            out = hotspot._select([(0, np.array([0, 1]), self.present)], self._cands(), np.zeros_like(big[0]),
                                  np.zeros_like(big[1]), big[0], big[1], W, H, L, 2.0, 1.0, {}, work_limit=50)
        self.assertTrue(np.array_equal(out[0], self.present))

    def test_stage2_lower_overflow_kept(self):
        """A stage-2 answer with less overflow than its start but a higher cost (stage 1 stopped short of the least
        overflow: its node limit) is kept: overflow first, then cost."""
        from unittest import mock
        import scipy.optimize
        W, H, L = self.W, self.H, self.L

        def milp(c, **k):
            K = k['integrality'].astype(bool).sum()
            x = np.zeros(len(c))
            x[1 if np.any(c[:K]) else 0] = 1         # (stage 1: the present route, overflow 1; stage 2: around, 0)
            return mock.Mock(x=x)
        ch, cv = np.full((L, H, W - 1), 9.0), np.full((L, H - 1, W), 9.0)
        ch[0, 0, 0] = 0.0                            # (the present route's edge: no capacity)
        with mock.patch.object(scipy.optimize, 'milp', milp):
            out = hotspot._select([(0, np.array([0, 1]), self.present)], self._cands(), np.zeros_like(ch),
                                  np.zeros_like(cv), ch, cv, W, H, L, 2.0, 1.0, {}, work_limit=50)
        self.assertTrue(np.array_equal(out[0], self.around))

    def test_region_keeps_present(self):
        """A program answer with the region's exact overflow but costlier is not applied."""
        from unittest import mock
        W, H, L = self.W, self.H, self.L
        dh = np.zeros((L, H, W - 1), np.int64); dh[0, 0, 0] = 1
        job = dict(rid=0, W=W, H=H, L=L, nets=[(7, self.present, np.array([0, 1]))], seed=0, capped=False,
                   ch=np.full((L, H, W - 1), 9.0), cv=np.full((L, H - 1, W), 9.0), dh=dh,
                   dv=np.zeros((L, H - 1, W), np.int64), okh=np.ones((L, H, W - 1), bool),
                   okv=np.ones((L, H - 1, W), bool), okh_l=np.ones(L, bool), okv_l=np.ones(L, bool), via_weight=2.0,
                   cand_rounds=0, min_rounds=0, cg_rounds=0, slack=1, time_limit=1.0, hist=1.0, pres=1.0,
                   pres_grow=1.5, wl_cap=None, work_limit=50, region_time=None, cg_tol=0.0)
        with mock.patch.object(hotspot, '_select', lambda *a, **k: [self.around]):
            _, out, _ = hotspot._solve_region(job)
        self.assertEqual(out, {})
        with mock.patch.object(hotspot, '_select', lambda *a, **k: [self.present]):
            self.assertEqual(hotspot._solve_region(job)[1], {})


class SteinerLimitTest(unittest.TestCase):
    def test_bounded_search_same_trees(self):
        """The Steiner steps' distance-limited Dijkstra (raised until a terminal is reached) gives the trees of the
        unbounded search, edge for edge, on a region with uneven costs and a run of nets (the running ratio adapts)."""
        W, H, L = 24, 20, 4
        okh_l = np.array([False, True, False, True]); okv_l = np.array([False, False, True, False])
        trees = []
        for bounded in (True, False):
            G = hotspot._Graph(W, H, L, okh_l, okv_l)
            G.bounded = bounded
            r = np.random.default_rng(7)
            out = []
            for _ in range(40):
                costh = np.where(okh_l[:, None, None], 1 + 3 * r.random((L, H, W - 1)) ** 4, hotspot.INF)
                costv = np.where(okv_l[:, None, None], 1 + 3 * r.random((L, H - 1, W)) ** 4, hotspot.INF)
                czb = np.full((L - 1, H, W), 2.0)
                k = int(r.integers(2, 9))
                terms = (r.integers(1, L, k) * H + r.integers(0, H, k)) * W + r.integers(0, W, k)
                out.append(np.sort(G.tree(costh, costv, czb, terms)))
            trees.append(out)
        for a, b in zip(*trees):
            self.assertTrue(np.array_equal(a, b))


class CugrHotspotTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.d = need(GCD)
        cls.d.load_reference()

    def test_off_and_clean(self):
        """hotspot=False is the default; on routes without overflow hotspot=True changes nothing."""
        rt0, st0 = route.global_route(self.d, engine='cugr', verbose=False)
        rt1, st1 = route.global_route(self.d, engine='cugr', verbose=False, hotspot=True)
        self.assertEqual(st0['overflow_3d'], 0)
        self.assertTrue(np.array_equal(rt0.seg, rt1.seg) and np.array_equal(rt0.seg_net, rt1.seg_net))
        self.assertNotIn('hotspot', st1)

    def test_option(self):
        kw = dict(engine='cugr', verbose=False, adjustment=ADJ, iterations=1, maze_rounds=0)
        rt0, st0 = route.global_route(self.d, **kw)
        rt1, st1 = route.global_route(self.d, hotspot=True, **kw)
        self.assertGreater(st0['overflow_3d'], 0)
        hs = st1['hotspot']
        self.assertEqual(hs['overflow_3d_before'], st0['overflow_3d'])
        self.assertEqual(st1['overflow_3d'], hs['overflow_3d'])
        self.assertLess(st1['overflow_3d'], st0['overflow_3d'])
        self.assertEqual(st1['vias'], rt1.vias())
        self.assertTrue((pieces(rt1, self.d.raw['n_ptr'])[rt1.routed()] == 1).all())

    def test_params_owned_by_cugr(self):
        """hotspot_params cannot set what the repair takes from the routing (pos, adjustment, layers, capacity): cugr,
        global_route(timing=True) and the pattern engine, checked before routing."""
        for k in ('pos', 'capacity', 'adjustment', 'layers'):
            for kw in ({'engine': 'cugr'}, {'timing': True}, {'engine': 'pattern'}):
                with self.assertRaisesRegex(ValueError, k):
                    route.global_route(self.d, verbose=False, hotspot=True, hotspot_params={k: None}, **kw)

    def test_after_routing_params(self):
        """after_routing (the routers' shared step) refuses routing-owned params for any caller, also on routes
        without overflow."""
        rt, st = route.global_route(self.d, engine='cugr', verbose=False)
        with self.assertRaisesRegex(ValueError, 'capacity'):
            hotspot.after_routing(self.d, rt, dict(st), {'capacity': None})

    def test_params_need_hotspot(self):
        """hotspot_params without hotspot=True would be ignored: ValueError, on cugr, global_route(timing=True) and
        the pattern engine, before routing; an empty dict is fine."""
        for kw in ({'engine': 'cugr'}, {'timing': True}, {}):
            with self.assertRaisesRegex(ValueError, 'hotspot=True'):
                route.global_route(self.d, verbose=False, hotspot_params={'rounds': 1}, **kw)
        route.global_route(self.d, engine='cugr', verbose=False, hotspot_params={})

    def test_params_verbose(self):
        """hotspot_params may set verbose (the repair's own; it was a duplicate keyword): it prints with a quiet
        router, and is quiet with a verbose one."""
        import contextlib
        import io
        kw = dict(verbose=False, adjustment=ADJ, iterations=1, maze_rounds=0, hotspot=True)
        for extra, hp, printed in (({'engine': 'cugr'}, {'verbose': True, 'rounds': 1, 'timing': None}, True),
                                   ({'timing': True}, {'verbose': False, 'rounds': 1, 'timing': None}, False)):
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                _, st = route.global_route(self.d, hotspot_params=hp, **dict(kw, **extra))
            self.assertIn('hotspot', st)
            self.assertEqual('hotspot: round' in out.getvalue(), printed)
        out = io.StringIO()                                    # (the pattern engine: verbose by default, the repair too)
        with contextlib.redirect_stdout(out):
            route.global_route(self.d, adjustment=ADJ, iterations=2, la_iterations=2, hotspot=True,
                               hotspot_params={'rounds': 1, 'timing': None})
        self.assertIn('hotspot: round', out.getvalue())

    def test_timing_true(self):
        """global_route(timing=True, hotspot=True): the repair after the timing-driven routing, its stats folded in;
        hotspot=False (the default) is the timing-driven routing alone."""
        kw = dict(timing=True, verbose=False, adjustment=ADJ, iterations=1, maze_rounds=0)
        rt0, st0 = route.global_route(self.d, **kw)
        rt1, st1 = route.global_route(self.d, hotspot=True, hotspot_params={'timing': None}, **kw)
        self.assertGreater(st0['overflow_3d'], 0)
        self.assertNotIn('hotspot', st0)
        hs = st1['hotspot']
        self.assertEqual(hs['overflow_3d_before'], st0['overflow_3d'])
        self.assertEqual(st1['overflow_3d'], hs['overflow_3d'])
        self.assertLess(st1['overflow_3d'], st0['overflow_3d'])
        self.assertEqual(st1['vias'], rt1.vias())
        self.assertGreaterEqual(st1['seconds'], hs['seconds'])


class SegmentsTest(unittest.TestCase):
    """hotspot._segments, the changed nets' segments from unit wires: no design needed."""

    @staticmethod
    def _open(seg, pins):
        """Pieces of seg (end points meet at equal (x, y, level)) and the pins (x, y, level)."""
        from scipy.sparse import coo_matrix
        from scipy.sparse.csgraph import connected_components
        k = np.concatenate([seg[:, :3], seg[:, 3:], np.asarray(pins, np.int64).reshape(-1, 3)])
        _, inv = np.unique(k, axis=0, return_inverse=True)
        inv = inv.ravel(); S = len(seg); m = int(inv.max()) + 1
        return connected_components(coo_matrix((np.ones(S), (inv[:S], inv[S:2 * S])), shape=(m, m)),
                                    directed=False)[0]

    def test_branch_on_one_layer(self):
        """A tap on a layer's trunk without a via (a layer carrying both directions, as a route read from another
        router may): the trunk splits at the branch point, so every end meets another (one piece)."""
        w = np.asarray([(0, 0, x, 0) for x in range(4)] + [(1, 0, 1, 0)], np.int64)     # trunk x 0-4, tap at x 1
        v = np.zeros((0, 3), np.int64)
        pins = [(0, 0, 0), (0, 4, 0), (0, 1, 1)]
        seg = hotspot._segments(w, v, pins, 1, 0, 0)
        self.assertEqual(self._open(seg, [(x, y, l + 1) for l, x, y in pins]), 1)

    def test_straight_runs(self):
        """A straight run through no branch, via or pin stays one segment; a via splits it."""
        w = np.asarray([(0, 1, x, 2) for x in range(5)], np.int64)
        seg = hotspot._segments(w, np.zeros((0, 3), np.int64), [], 1, 0, 0)
        self.assertEqual(seg.tolist(), [[0, 2, 2, 5, 2, 2]])
        seg = hotspot._segments(w, np.asarray([(0, 3, 2)], np.int64), [], 1, 0, 0)
        self.assertEqual(sorted(seg.tolist()), [[0, 2, 2, 3, 2, 2], [3, 2, 1, 3, 2, 2], [3, 2, 2, 5, 2, 2]])


class PatternHotspotTest(unittest.TestCase):
    """global_route(engine='pattern', hotspot=True): the repair on the evaluation router's routes."""
    @classmethod
    def setUpClass(cls):
        cls.d = need(GCD)
        cls.d.load_reference()

    def test_off_and_clean(self):
        rt0, st0 = route.global_route(self.d, verbose=False)
        rt1, st1 = route.global_route(self.d, verbose=False, hotspot=True)
        self.assertEqual(st0['overflow_3d'], 0)
        self.assertTrue(np.array_equal(rt0.seg, rt1.seg) and np.array_equal(rt0.seg_net, rt1.seg_net))
        self.assertNotIn('hotspot', st1)
        self.assertTrue(hasattr(rt1, '_router_state'))           # (unrepaired: still incremental)

    def test_option(self):
        kw = dict(verbose=False, adjustment=ADJ, iterations=2, la_iterations=2)
        rt0, st0 = route.global_route(self.d, **kw)
        rt1, st1 = route.global_route(self.d, hotspot=True, hotspot_params={'rounds': 2}, **kw)
        self.assertGreater(st0['overflow_3d'], 0)
        hs = st1['hotspot']
        self.assertEqual(hs['overflow_3d_before'], st0['overflow_3d'])
        self.assertEqual(st1['overflow_3d'], hs['overflow_3d'])
        self.assertLess(st1['overflow_3d'], st0['overflow_3d'])
        self.assertLessEqual(len(hs['rounds']), 2)
        self.assertEqual(st1['vias'], rt1.vias())
        self.assertEqual(st1['engine'], 'pattern')
        self.assertTrue((pieces(rt1, self.d.raw['n_ptr'])[rt1.routed()] == 1).all())
        # the same through the design's method, positional pos
        rt2, st2 = self.d.global_route(None, verbose=False, adjustment=ADJ, iterations=2, la_iterations=2, hotspot=True,
                                       hotspot_params={'rounds': 2})
        self.assertEqual(st2['overflow_3d'], st1['overflow_3d'])


if __name__ == '__main__':
    unittest.main()

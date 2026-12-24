"""Timing-driven global routing (d.global_route(timing=True): attar.algo.tdgr on the cugr engine's timing= term)."""
import unittest

import numpy as np

from common import need

from attar.eval import route
from attar.algo import tdgr

from test_cugr import components

AES = 'after_fp/orfs_asap7/aes'


class TdgrTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.d = need(AES)
        cls.d.load_reference()
        cls.rt, cls.st = route.global_route(cls.d, engine='cugr', verbose=False)
        cls.tm = cls.d.timing(routes=cls.rt)

    def test_inputs(self):
        tin = tdgr.timing_inputs(self.d, self.tm, lam=30)
        P = len(self.d.raw['p_cell'])
        self.assertEqual(len(tin['w']), P)
        self.assertTrue(((tin['w'] >= 0) & (tin['w'] <= 1)).all())
        self.assertGreater((tin['w'] > 0.5).sum(), 0)              # the worst paths' pins weigh about 1
        rd = tin['rdrv']
        self.assertTrue((rd >= 0).all() and np.median(rd[rd > 0]) > 0.1)   # kohm
        self.assertTrue((tin['r'][1:9] > 0).all())                  # M2..M9

    def test_zero_weights_same_routes(self):
        """Weights 0: the timing term is 0, the routes are cugr's; and on a GPU cugr's are 1.1.0's (#4: the same
        hash on a GB10 and an RTX 3080 Ti, Triton 3.0 and 3.6)."""
        import hashlib
        tin = tdgr.timing_inputs(self.d, self.tm, lam=30, w=np.zeros(len(self.d.raw['p_cell'])))
        rt, _ = route.global_route(self.d, engine='cugr', verbose=False, timing=tin)
        self.assertTrue(np.array_equal(rt.seg, self.rt.seg))
        if self.d.device.type == 'cuda':
            h = hashlib.sha1(np.ascontiguousarray(rt.seg, np.int64).tobytes()
                             + np.ascontiguousarray(rt.seg_net, np.int64).tobytes()).hexdigest()[:12]
            self.assertEqual(h, 'b4a613a8d2e2')

    def test_timing_driven(self):
        tin = tdgr.timing_inputs(self.d, self.tm, lam=30, alpha=0.6, first=0.5, decay=0.8)
        rt, st = route.global_route(self.d, engine='cugr', verbose=False, timing=tin)
        self.assertEqual(st['overflow_3d'], 0)
        rt._n_ptr = self.d.raw['n_ptr']
        self.assertTrue((components(rt)[rt.routed()] == 1).all())
        tm = self.d.timing(routes=rt)
        self.assertGreater(tm.tns, self.tm.tns)                      # better TNS than cugr's

    def test_timing_true(self):
        """global_route(timing=True): from cugr's final state, the critical nets ripped up first (then negotiation
        as usual: test_only_critical_ripped); routed, connected, no overflow, better TNS than cugr's; it implies
        engine='cugr' (engine='pattern' with it is an error)."""
        rt, st = route.global_route(self.d, timing=True, verbose=False)       # (no engine=: cugr)
        self.assertEqual(st['engine'], 'cugr')
        self.assertEqual(st['overflow_3d'], 0)
        rt._n_ptr = self.d.raw['n_ptr']
        self.assertTrue((components(rt)[rt.routed()] == 1).all())
        self.assertGreater(self.d.timing(routes=rt).tns, self.tm.tns)
        rt2, _ = self.d.global_route(engine='cugr', timing=True, verbose=False)
        self.assertTrue(np.array_equal(rt.seg, rt2.seg))
        with self.assertRaises(ValueError):
            route.global_route(self.d, engine='pattern', timing=True)
        with self.assertRaises(ValueError):
            route.global_route(self.d, timing=True, previous=rt)

    def test_only_critical_ripped(self):
        """timing=True from the plain run's state rips up only the critical nets: with no negotiation or maze after
        (iterations=0, maze_rounds=0, no gate or guard), the nets whose routes changed all have a sink of weight
        warm_w."""
        from attar.algo.cugr import global_route as cugr
        kw = dict(iterations=0, maze_rounds=0)
        rp, _ = cugr(self.d, verbose=False, via_cost=2.5, **kw)            # (tdgr.route's plain run)
        tin = tdgr.timing_inputs(self.d, self.d.timing(routes=rp), tns=0.5)
        nw = np.zeros(len(self.d.raw['n_ptr']) - 1)
        np.maximum.at(nw, self.d.p_net.cpu().numpy(), tin['w'])
        rt, st = tdgr.route(self.d, guard=False, congested=None, **kw)
        self.assertEqual(st['nets_ripped'], [])
        a = {tuple(r) for r in np.c_[rp.seg_net, rp.seg].tolist()}
        b = {tuple(r) for r in np.c_[rt.seg_net, rt.seg].tolist()}
        changed = np.unique([r[0] for r in a ^ b])
        self.assertGreater(len(changed), 0)
        self.assertTrue((nw[changed] >= 0.5).all())

    def test_dispatch(self):
        """timing=1 / np.True_ as True; other values, more than five positional arguments, a positional argument
        also by keyword and tdgr's own arguments raise."""
        rt, _ = route.global_route(self.d, timing=True, verbose=False)
        for t in (1, np.True_):
            r2, _ = route.global_route(self.d, timing=t, verbose=False)
            self.assertTrue(np.array_equal(rt.seg, r2.seg))
        with self.assertRaises(TypeError):
            route.global_route(self.d, timing='yes')
        with self.assertRaises(TypeError):
            route.global_route(self.d, None, None, None, None, False, 1, timing=True)
        with self.assertRaises(TypeError):
            route.global_route(self.d, None, timing=True, pos=None)
        for k in ('warm', 'keep_state', 'timing'):
            with self.assertRaises(TypeError):
                tdgr.route(self.d, **{k: None})

    def test_missing_timing(self):
        """A design without Liberty: MissingFacts before any routing (not plain routes)."""
        from attar.facts import MissingFacts
        d = need('after_fp/ispd2018/test1')
        with self.assertRaises(MissingFacts):
            d.global_route(timing=True, verbose=False)

    def test_warm_nothing_to_rip(self):
        """A warm run with no net at warm_w (nothing ripped up): the earlier run's routes; timing=True with no
        critical net returns the plain run."""
        from attar.algo.cugr import global_route as cugr
        rp, sp = cugr(self.d, verbose=False, keep_state=True)
        tin = tdgr.timing_inputs(self.d, self.tm, alpha=(0.0, 1.0), alpha_pick=True, alpha_sink=(1.0,))
        tin['warm_w'] = float(tin['w'].max()) + 1.0                 # (above every weight, tns factor included)
        rt, st = cugr(self.d, verbose=False, timing=tin, warm=sp.pop('state'))
        key = lambda r: np.unique(np.c_[r.seg_net, r.seg], axis=0)
        self.assertTrue(np.array_equal(key(rt), key(rp)))
        _, st = tdgr.route(self.d, warm_w=np.inf)
        self.assertEqual(st.get('timing_critical_nets'), 0)

    def test_gate(self):
        """A congested plain run (the gate forced here): plain cugr also at its own via cost, the lower overflow
        returned (cugr's own on a tie, so engine='cugr''s routes)."""
        from attar.algo import cugr
        rt, st = tdgr.route(self.d, congested=-1.0)
        self.assertEqual(st['timing_gate']['used'], 'default')                   # a tie (no overflow): cugr's own
        self.assertTrue(np.array_equal(rt.seg, self.rt.seg))
        self.assertIn('timing_congested', st)
        real = cugr.global_route

        def fake(d, *a, **kw):                  # cugr's own via cost made to overflow more
            r, s = real(d, *a, **kw)
            if 'via_cost' not in kw:
                s['overflow_3d'] += 1.0
            return r, s
        cugr.global_route = fake
        try:
            rt2, st2 = tdgr.route(self.d, congested=-1.0)
        finally:
            cugr.global_route = real
        self.assertEqual(st2['timing_gate']['used'], 'via_cost')
        self.assertEqual(st2['timing_gate']['overflow_3d_default'], st['overflow_3d'] + 1.0)
        self.assertLessEqual(st2['overflow_3d'], st2['timing_gate']['overflow_3d_default'])

    def test_triton_dp_timing(self):
        """On a GPU: the Triton DP (double precision) with the timing terms routes as the torch DP."""
        from attar.algo import cugr
        if self.d.device.type != 'cuda' or not cugr._HAS_TRITON:
            self.skipTest('no GPU or no Triton')
        tin = tdgr.timing_inputs(self.d, self.tm, lam=30, decay=0.8)
        old = cugr._TRITON_DP, cugr._DP_FP32
        try:
            out = []
            for tri in (False, True):
                cugr._TRITON_DP, cugr._DP_FP32 = tri, False
                rt, _ = route.global_route(self.d, engine='cugr', verbose=False, timing=tin, maze_rounds=0)
                out.append(np.unique(np.c_[rt.seg_net, rt.seg], axis=0))
        finally:
            cugr._TRITON_DP, cugr._DP_FP32 = old
        self.assertTrue(np.array_equal(out[0], out[1]))


if __name__ == '__main__':
    unittest.main()
